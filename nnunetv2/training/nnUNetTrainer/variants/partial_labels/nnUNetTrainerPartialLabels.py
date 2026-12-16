"""
Training on a union of partially annotated datasets (each source annotates only some of the classes).

Example: COVID-19 scans annotate GGO only, LIDC scans annotate nodules only, CTPA scans annotate emboli only. In a plain
merge the unannotated classes count as background, so the network is taught that a nodule in a COVID scan is
background. Here the loss is marginal (Shi et al., "Marginal loss and exclusion loss for partially supervised
multi-organ segmentation", MedIA 2021): for each sample, the softmax probabilities of the classes its source does not
annotate are summed into background before cross entropy and Dice are computed, so predicting an unannotated class is
neither rewarded nor punished. Dice is computed per class only over the samples whose source annotates that class.

The dataset.json must contain
    "partial_annotation": {
        "prefix_to_labels": {"covid_": [1], "lidc_": [2], "fumpe_": [3]},   # case-id prefix -> annotated fg labels
        "source_sampling_weights": {"covid_": 1, "lidc_": 1, "fumpe_": 1}   # optional, default: equal per source
    }
Training and validation cases are drawn so that every source has the given share of the samples (uniform within a
source), otherwise the largest source dominates. The ignore label works as usual.

The online pseudo Dice only counts a class on samples whose source annotates it. perform_actual_validation is the
unchanged nnU-Net one: its summary.json scores every class on every case, which is not meaningful for partially
annotated data; evaluate the exported predictions per source instead.
"""
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch import autocast, nn

from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.helpers import dummy_context

_NEG = -1e9


class MarginalDCCELoss(nn.Module):
    """
    CE + soft Dice on marginalized softmax probabilities. Set `annotated` (bool tensor, batch x classes, column 0 =
    background) before every call; classes that are False for a sample are merged into that sample's background.
    """

    def __init__(self, ignore_label=None, batch_dice: bool = True, smooth: float = 1e-5,
                 weight_ce: float = 1., weight_dice: float = 1.):
        super().__init__()
        self.ignore_label = ignore_label
        self.batch_dice = batch_dice
        self.smooth = smooth
        self.weight_ce = weight_ce
        self.weight_dice = weight_dice
        self.annotated = None

    def marginal_log_probs(self, logits: torch.Tensor, annotated: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        b, c = logits.shape[:2]
        a = annotated.to(logits.device).bool().clone()
        a[:, 0] = True
        a = a.view(b, c, *([1] * (logits.ndim - 2)))
        is_bg = torch.zeros_like(a)
        is_bg[:, 0] = True
        merged_bg = torch.logsumexp(torch.where(~a | is_bg, logits, torch.full_like(logits, _NEG)), 1, keepdim=True)
        kept = torch.where(a, logits, torch.full_like(logits, _NEG))
        return torch.log_softmax(torch.cat((merged_bg, kept[:, 1:]), 1), 1)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        assert self.annotated is not None, 'set MarginalDCCELoss.annotated before calling the loss'
        num_classes = logits.shape[1]
        log_q = self.marginal_log_probs(logits, self.annotated)
        t = target[:, 0].long()
        valid = torch.ones_like(t, dtype=torch.bool) if self.ignore_label is None else t != self.ignore_label
        t = torch.where(valid, t, torch.zeros_like(t))

        nll = -log_q.gather(1, t[:, None])[:, 0]
        ce = (nll * valid).sum() / valid.sum().clamp_min(1)

        spatial = tuple(range(2, logits.ndim))
        v = valid[:, None].float()
        q = log_q.exp() * v
        onehot = F.one_hot(t, num_classes).movedim(-1, 1).float() * v
        intersect = (q * onehot).sum(spatial)  # b x c
        pred_sum = q.sum(spatial)
        gt_sum = onehot.sum(spatial)
        a = self.annotated.to(logits.device).bool()[:, 1:]
        if self.batch_dice:
            af = a.float()
            dc = (2 * (intersect[:, 1:] * af).sum(0) + self.smooth) / \
                 ((pred_sum[:, 1:] * af).sum(0) + (gt_sum[:, 1:] * af).sum(0) + self.smooth).clamp_min(1e-8)
            present = a.any(0)
            dice_loss = -dc[present].mean() if present.any() else logits.sum() * 0
        else:
            dc = (2 * intersect[:, 1:] + self.smooth) / (pred_sum[:, 1:] + gt_sum[:, 1:] + self.smooth).clamp_min(1e-8)
            dice_loss = -dc[a].mean() if a.any() else logits.sum() * 0
        return self.weight_ce * ce + self.weight_dice * dice_loss


class nnUNetTrainerPartialLabels(nnUNetTrainer):
    def initialize(self):
        pa = self.dataset_json.get('partial_annotation')
        assert pa is not None, 'nnUNetTrainerPartialLabels needs "partial_annotation" in dataset.json'
        self.prefix_to_labels = {p: [int(l) for l in ls] for p, ls in pa['prefix_to_labels'].items()}
        self.source_sampling_weights = pa.get('source_sampling_weights', {p: 1. for p in self.prefix_to_labels})
        super().initialize()

    def _source(self, key: str) -> str:
        matches = [p for p in self.prefix_to_labels if key.startswith(p)]
        assert len(matches) == 1, f'case {key} matches {len(matches)} prefixes of partial_annotation'
        return matches[0]

    def _annotated_mask(self, keys) -> torch.Tensor:
        num_heads = self.label_manager.num_segmentation_heads
        m = torch.zeros((len(keys), num_heads), dtype=torch.bool)
        m[:, 0] = True
        for i, k in enumerate(keys):
            m[i, self.prefix_to_labels[self._source(k)]] = True
        return m

    def _build_loss(self):
        assert not self.label_manager.has_regions, 'region-based training is not supported'
        self._marginal_loss = MarginalDCCELoss(self.label_manager.ignore_label,
                                               batch_dice=self.configuration_manager.batch_dice)
        loss = self._marginal_loss
        if self.enable_deep_supervision:
            weights = np.array([1 / (2 ** i) for i in range(len(self._get_deep_supervision_scales()))])
            weights[-1] = 1e-6 if self.is_ddp else 0
            loss = DeepSupervisionWrapper(loss, weights / weights.sum())
        return loss

    def _sampling_probabilities(self, identifiers) -> np.ndarray:
        sources = [self._source(k) for k in identifiers]
        counts = {s: sources.count(s) for s in set(sources)}
        total_w = sum(self.source_sampling_weights[s] for s in counts)
        p = np.array([self.source_sampling_weights[s] / total_w / counts[s] for s in sources])
        return p / p.sum()

    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        patch_size = self.configuration_manager.patch_size
        deep_supervision_scales = self._get_deep_supervision_scales()
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        tr_transforms = self.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
            regions=None, ignore_label=self.label_manager.ignore_label)
        val_transforms = self.get_validation_transforms(deep_supervision_scales, is_cascaded=self.is_cascaded,
                                                        foreground_labels=self.label_manager.foreground_labels,
                                                        regions=None, ignore_label=self.label_manager.ignore_label)
        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        p_tr = self._sampling_probabilities(dataset_tr.identifiers)
        p_val = self._sampling_probabilities(dataset_val.identifiers)
        for name, ds in (('training', dataset_tr), ('validation', dataset_val)):
            per_source = {s: sum(k.startswith(s) for k in ds.identifiers) for s in self.prefix_to_labels}
            self.print_to_log_file(f'{name} cases per source: {per_source}, sampling weights per source: '
                                   f'{self.source_sampling_weights}')
        dl_tr = nnUNetDataLoader(dataset_tr, self.batch_size, initial_patch_size, self.configuration_manager.patch_size,
                                 self.label_manager, oversample_foreground_percent=self.oversample_foreground_percent,
                                 sampling_probabilities=p_tr, pad_sides=None, transforms=tr_transforms,
                                 probabilistic_oversampling=self.probabilistic_oversampling)
        dl_val = nnUNetDataLoader(dataset_val, self.batch_size, self.configuration_manager.patch_size,
                                  self.configuration_manager.patch_size, self.label_manager,
                                  oversample_foreground_percent=self.oversample_foreground_percent,
                                  sampling_probabilities=p_val, pad_sides=None, transforms=val_transforms,
                                  probabilistic_oversampling=self.probabilistic_oversampling)
        allowed_num_processes = get_allowed_n_proc_DA()
        if allowed_num_processes == 0:
            mt_gen_train = SingleThreadedAugmenter(dl_tr, None)
            mt_gen_val = SingleThreadedAugmenter(dl_val, None)
        else:
            mt_gen_train = NonDetMultiThreadedAugmenter(data_loader=dl_tr, transform=None,
                                                        num_processes=allowed_num_processes,
                                                        num_cached=max(6, allowed_num_processes // 2), seeds=None,
                                                        pin_memory=self.device.type == 'cuda', wait_time=0.002)
            mt_gen_val = NonDetMultiThreadedAugmenter(data_loader=dl_val, transform=None,
                                                      num_processes=max(1, allowed_num_processes // 2),
                                                      num_cached=max(3, allowed_num_processes // 4), seeds=None,
                                                      pin_memory=self.device.type == 'cuda', wait_time=0.002)
        _ = next(mt_gen_train)
        _ = next(mt_gen_val)
        return mt_gen_train, mt_gen_val

    def train_step(self, batch: dict) -> dict:
        self._marginal_loss.annotated = self._annotated_mask(batch['keys'])
        return super().train_step(batch)

    def validation_step(self, batch: dict) -> dict:
        annotated = self._annotated_mask(batch['keys'])
        self._marginal_loss.annotated = annotated
        data = batch['data'].to(self.device, non_blocking=True)
        target = batch['target']
        target = [i.to(self.device, non_blocking=True) for i in target] if isinstance(target, list) else \
            target.to(self.device, non_blocking=True)
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            del data
            l = self.loss(output, target)
        if self.enable_deep_supervision:
            output, target = output[0], target[0]

        seg = output.argmax(1)
        t = target[:, 0].long()
        valid = torch.ones_like(t, dtype=torch.bool) if not self.label_manager.has_ignore_label else \
            t != self.label_manager.ignore_label
        spatial = tuple(range(1, seg.ndim))
        num_heads = output.shape[1]
        tp, fp, fn = (np.zeros(num_heads - 1) for _ in range(3))
        a = annotated.numpy()
        for c in range(1, num_heads):
            p_c, g_c = (seg == c) & valid, (t == c) & valid
            per_sample = [(p_c & g_c).sum(spatial), (p_c & ~g_c).sum(spatial), (~p_c & g_c).sum(spatial)]
            per_sample = [x.cpu().numpy() * a[:, c] for x in per_sample]
            tp[c - 1], fp[c - 1], fn[c - 1] = (x.sum() for x in per_sample)
        return {'loss': l.detach().cpu().numpy(), 'tp_hard': tp, 'fp_hard': fp, 'fn_hard': fn}
