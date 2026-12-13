"""Training loop for the pose heads on a frozen CoFiI2P backbone.

Multi-GPU: launch with torchrun (one process per GPU). Each rank runs the frozen backbone and the head on its
own `train.frames_per_step` frames (global batch = world_size x frames_per_step); head gradients are averaged
with one all-reduce per step. Validation, checkpoints and logging happen on rank 0 only.
"""
import copy
import datetime
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter

from i2pflow.builders import build_backbone, build_head, build_space
from i2pflow.config import save_config
from i2pflow.data.datasets import build_loader, build_options, gt_pose, to_device
from i2pflow.engine.evaluator import evaluate_head, format_summary, save_results, summarize
from i2pflow.paths import resolve


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step=None):
        # warmup (as in TF/timm): the average starts near the live weights instead of carrying the random init
        # (with a fixed 0.999, 37% of the init is still in the EMA after 1k steps)
        d = self.decay if step is None else min(self.decay, (1 + step) / (10 + step))
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.mul_(d).add_(p.detach(), alpha=1 - d)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)


def lr_at(step, tc):
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / tc.warmup_steps
    p = (step - tc.warmup_steps) / max(tc.total_steps - tc.warmup_steps, 1)
    return tc.lr * (tc.min_lr_ratio + (1 - tc.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


def _amp_dtype(name):
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[name]


def _dist_setup():
    """(rank, world_size, local_rank); initialises NCCL when launched by torchrun with >1 process."""
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world <= 1:
        return 0, 1, 0
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    # rank 0 validates (~5 min) while the others wait at a barrier: allow for that
    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=1))
    return dist.get_rank(), dist.get_world_size(), local


class WandbLogger:
    """Thin wrapper so the trainer runs unchanged with wandb off. Resuming a run directory continues its wandb run."""

    def __init__(self, cfg, out_dir, active=True):
        wc = cfg.get("wandb") or {}
        self.run = None
        if not active or not wc.get("enabled", False) or wc.get("mode") == "disabled":
            return
        import wandb
        id_file = out_dir / "wandb_id.txt"
        run_id = id_file.read_text().strip() if id_file.exists() else wandb.util.generate_id()
        id_file.write_text(run_id)
        self.run = wandb.init(project=wc.get("project", "i2pflow"), entity=wc.get("entity"), name=out_dir.name,
                              id=run_id, resume="allow", dir=str(out_dir), mode=wc.get("mode", "online"),
                              tags=list(wc.get("tags") or []) + [cfg.method, cfg.data.dataset, cfg.pose.dof],
                              config=cfg.to_dict())
        self.run.define_metric("train/step")
        self.run.define_metric("val/*", step_metric="train/step")
        self.run.define_metric("train/*", step_metric="train/step")

    def log(self, metrics, step):
        if self.run is not None:
            self.run.log({**metrics, "train/step": step})

    def summary(self, **kv):
        if self.run is not None:
            self.run.summary.update(kv)

    def finish(self):
        if self.run is not None:
            self.run.finish()


class Trainer:
    def __init__(self, cfg, out_dir, resume=None):
        self.cfg = cfg
        self.tc = cfg.train
        self.out_dir = Path(out_dir)
        self.rank, self.world, local = _dist_setup()
        self.main = self.rank == 0
        if self.main:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            save_config(cfg, self.out_dir / "config.yaml")
        torch.manual_seed(cfg.seed)
        self.device = torch.device("cuda", local)

        self.space = build_space(cfg)
        self.opt = build_options(cfg)
        self.backbone = build_backbone(cfg, self.opt, self.device)
        self.head = build_head(cfg, self.space).to(self.device)
        if self.world > 1:
            for t in list(self.head.parameters()) + list(self.head.buffers()):
                dist.broadcast(t.data, 0)
            torch.manual_seed(cfg.seed + 1000 * self.rank)  # different tau / prior / self-cond draws per rank
        self.ema = EMA(self.head, self.tc.ema_decay) if self.tc.ema_decay > 0 else None
        self.optim = torch.optim.AdamW(self.head.parameters(), lr=self.tc.lr, weight_decay=self.tc.weight_decay,
                                       betas=tuple(self.tc.betas))
        self.scaler = torch.cuda.amp.GradScaler(enabled=_amp_dtype(cfg.model.amp) == torch.float16)
        self.step = 0
        self.best = -float("inf")
        if resume:
            self.load(resume)

        self.train_loader = build_loader(cfg, "train", distributed=self.world > 1)
        self.val_loader = self.writer = None
        if self.main:
            self.val_loader = build_loader(cfg, "val", shuffle=False, batch_size=cfg.eval.frames_per_batch)
            self.writer = SummaryWriter(str(self.out_dir / "tb"))
        self.wb = WandbLogger(cfg, self.out_dir, active=self.main)
        if self.main:
            n_params = sum(p.numel() for p in self.head.parameters())
            self.wb.summary(head_params=n_params, train_frames=len(self.train_loader.dataset),
                            val_frames=len(self.val_loader.dataset), world_size=self.world,
                            global_frames_per_step=self.world * self.tc.frames_per_step)
            print(f"head: {cfg.method}, {n_params / 1e6:.2f}M params | train frames {len(self.train_loader.dataset)}"
                  f" | val frames {len(self.val_loader.dataset)} | {self.world} GPU(s) x {self.tc.frames_per_step}"
                  f" frames/step | out {self.out_dir}", flush=True)

    # ---- checkpointing ------------------------------------------------------

    def state(self):
        return {"step": self.step, "best": self.best, "head": self.head.state_dict(),
                "ema": self.ema.model.state_dict() if self.ema else None, "optim": self.optim.state_dict(),
                "scaler": self.scaler.state_dict(), "config": self.cfg.to_dict()}

    def save(self, name):
        if self.main:
            torch.save(self.state(), self.out_dir / name)

    def load(self, path):
        ck = torch.load(resolve(path), map_location=self.device)
        self.head.load_state_dict(ck["head"])
        if self.ema and ck.get("ema"):
            self.ema.model.load_state_dict(ck["ema"])
        self.optim.load_state_dict(ck["optim"])
        self.scaler.load_state_dict(ck["scaler"])
        self.step, self.best = ck["step"], ck["best"]
        if self.main:
            print(f"resumed from {path} at step {self.step}", flush=True)

    # ---- multi-GPU -----------------------------------------------------------

    def _allreduce_grads(self):
        """Average head gradients over ranks. A parameter with no gradient on every rank keeps grad=None, so
        AdamW skips it exactly as in single-GPU training (e.g. the self-conditioning path on steps where no
        rank used it). Runs before unscale_, so an fp16 overflow on any rank is seen by all of them."""
        ps = [p for p in self.head.parameters() if p.requires_grad]
        has = torch.tensor([p.grad is not None for p in ps], device=self.device, dtype=torch.float32)
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in ps]
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(has)
        dist.all_reduce(flat)
        flat.div_(self.world)
        for p, g, h in zip(ps, torch._utils._unflatten_dense_tensors(flat, grads), has.tolist()):
            p.grad = g.view_as(p) if h > 0 else None

    def _reduce_logs(self, logs):
        """Mean of each logged scalar over ranks, ignoring non-finite values (e.g. empty late-tau bins)."""
        keys = sorted(logs)
        v = torch.stack([torch.as_tensor(logs[k], dtype=torch.float32).to(self.device).reshape(()) for k in keys])
        ok = torch.isfinite(v)
        s = torch.stack([torch.where(ok, v, torch.zeros_like(v)), ok.float()])
        dist.all_reduce(s)
        return {k: (s[0, i] / s[1, i]).item() if s[1, i] > 0 else float("nan") for i, k in enumerate(keys)}

    # ---- loop ----------------------------------------------------------------

    def train_step(self, samples):
        samples = [to_device(s, self.device) for s in samples]
        R1, t1 = gt_pose(samples, self.device)
        feats = self.backbone(samples)
        self.head.train()
        loss, logs = self.head.loss(feats, R1, t1)  # PoseNet applies autocast internally (cfg.model.amp)
        for g in self.optim.param_groups:
            g["lr"] = lr_at(self.step, self.tc)
        self.optim.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        if self.world > 1:
            self._allreduce_grads()
        self.scaler.unscale_(self.optim)
        gnorm = torch.nn.utils.clip_grad_norm_(self.head.parameters(), self.tc.grad_clip)
        self.scaler.step(self.optim)
        self.scaler.update()
        if self.ema:
            self.ema.update(self.head, self.step)
        logs["grad_norm"] = gnorm
        logs["lr"] = torch.tensor(self.optim.param_groups[0]["lr"])
        return self._reduce_logs(logs) if self.world > 1 else logs

    def validate(self):
        model = self.ema.model if self.ema else self.head
        ec = self.cfg.eval
        res = evaluate_head(model, self.backbone, self.val_loader, self.space, ec, self.device,
                            max_frames=ec.val_max_frames, log_every=0)
        summ = summarize(res, self.space)
        scalars = {f"val/{k}": v for k, v in summ.items() if isinstance(v, (int, float)) and math.isfinite(v)}
        for k, v in scalars.items():
            self.writer.add_scalar(k, v, self.step)
        self.wb.log(scalars, self.step)
        print(f"[val step {self.step}] {format_summary(summ)}", flush=True)
        with open(self.out_dir / "val_log.jsonl", "a") as f:
            f.write(json.dumps({"step": self.step, **summ}) + "\n")
        return summ

    def fit(self):
        tc = self.tc
        t_last, acc = time.time(), {}
        epoch = 0
        while self.step < tc.total_steps:
            if self.world > 1:
                # a fresh shard order per epoch (offset by the resume step so a resumed run doesn't replay epoch 0)
                self.train_loader.sampler.set_epoch(epoch + self.step)
            epoch += 1
            for samples in self.train_loader:
                logs = self.train_step(samples)
                for k, v in logs.items():
                    v = float(v)
                    if math.isfinite(v):
                        acc.setdefault(k, []).append(v)
                self.step += 1
                if self.step % tc.log_every == 0 and self.main:
                    means = {k: sum(v) / len(v) for k, v in acc.items()}
                    for k, v in means.items():
                        self.writer.add_scalar(f"train/{k}", v, self.step)
                    dt = (time.time() - t_last) / tc.log_every
                    self.wb.log({**{f"train/{k}": v for k, v in means.items()}, "train/sec_per_it": dt,
                                 "train/frames_per_sec": self.world * tc.frames_per_step / max(dt, 1e-9)}, self.step)
                    print(f"step {self.step}/{tc.total_steps}  {dt:.2f}s/it  " +
                          "  ".join(f"{k}={v:.4g}" for k, v in means.items()), flush=True)
                    acc, t_last = {}, time.time()
                if self.step % tc.val_every == 0 or self.step == tc.total_steps:
                    if self.main:
                        summ = self.validate()
                        metric = summ[tc.select_metric] * (1 if tc.select_mode == "max" else -1)
                        if metric > self.best:
                            self.best = metric
                            self.save("best.pt")
                            self.wb.summary(**{f"best/{tc.select_metric}": summ[tc.select_metric],
                                               "best/step": self.step})
                    if self.world > 1:
                        dist.barrier()
                if self.step % tc.ckpt_every == 0 or self.step == tc.total_steps:
                    self.save("last.pt")
                if self.step >= tc.total_steps:
                    break
        if self.main:
            self.writer.close()
        self.wb.finish()
        if self.world > 1:
            dist.barrier()
            dist.destroy_process_group()


def load_head_for_eval(ckpt_path, cfg, device, use_ema=True):
    space = build_space(cfg)
    head = build_head(cfg, space).to(device)
    ck = torch.load(resolve(ckpt_path), map_location=device)
    head.load_state_dict(ck["ema"] if use_ema and ck.get("ema") else ck["head"])
    return head.eval(), space


__all__ = ["Trainer", "load_head_for_eval", "save_results"]
