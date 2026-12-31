"""Visible ink runs and components. A photo contains no temporal pen-up labels."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F


def soft_skeleton(x, steps=3):
    """Pool-based soft thinning, after Shit et al., CVPR 2021, Algorithm 1.

    Retain the differentiable grayscale ridges of 48px glyphs. This is a
    raster cue, with no claim about stroke chronology or topology guarantees.
    """
    def erode(image):
        return torch.minimum(-F.max_pool2d(-image,(3,1),1,(1,0)),
                             -F.max_pool2d(-image,(1,3),1,(0,1)))
    result = torch.zeros_like(x)
    for _ in range(steps+1):
        smaller=erode(x)
        opened=F.max_pool2d(smaller,3,1,1)
        result=result+(1-result)*F.relu(x-opened)
        x=smaller
    return result


def centerline_loss(pred,target):
    """Symmetric coverage with partial one-pixel tolerance for unaligned fonts."""
    images=torch.cat((pred,target),dim=0)
    skeletons=soft_skeleton(images)
    support=(.62*images+.38*F.max_pool2d(images,3,1,1)).roll(len(pred),0)
    precision,recall=(((support*skeletons).flatten(1).sum(1)+1e-5)/
                      (skeletons.flatten(1).sum(1)+1e-5)).chunk(2)
    return (1-2*precision*recall/(precision+recall).clamp_min(1e-6)).mean()


def oriented_runs(x):
    """Soft unbroken 3-pixel runs, horizontal, vertical and both diagonals.

    Averages within neighborhoods absorb small shifts. Neither the center
    nor the two endpoints alone can claim an unbroken line.
    """
    grid = F.pad(x, (1, 1, 1, 1))
    neighbors = torch.cat([
        grid[:, :, 1:-1, 2:], grid[:, :, 2:, 1:-1], grid[:, :, 2:, 2:], grid[:, :, 2:, :-2],
    ], dim=1)
    opposite = torch.cat([
        grid[:, :, 1:-1, :-2], grid[:, :, :-2, 1:-1], grid[:, :, :-2, :-2], grid[:, :, :-2, 2:],
    ], dim=1)
    return torch.minimum(x, torch.minimum(neighbors, opposite))


def continuity_loss(pred, target):
    # Compare the directional distribution as well as spatial location.
    a, b = oriented_runs(torch.cat((pred, target), dim=0)).chunk(2, dim=0)
    local = F.l1_loss(F.avg_pool2d(a, 6), F.avg_pool2d(b, 6))
    mass = F.l1_loss(a.mean((2, 3)), b.mean((2, 3)))
    project = sum(F.l1_loss(pred.mean(i), target.mean(i)) for i in [2, 3]) / 2
    return 0.4 * local + 0.4 * mass + 0.2 * project


def components(tiles):
    # Reject tiny antialiasing specks. A blank prediction is explicitly penalized.
    def count(tile, threshold):
        _, _, stats, _ = cv2.connectedComponentsWithStats((tile >= threshold).astype('uint8'), connectivity=8)
        return np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] >= 3)
    return np.asarray([[count(im, t) for t in (0.25, 0.45, 0.65)]
                       for im in np.asarray(tiles).reshape(-1, 48, 48)], dtype='f')


def ink_metrics(pred, target):
    a, b = components(pred), components(target)
    err = np.where((a == 0) & (b > 0), 48, np.abs(a - b))
    p, t = (torch.from_numpy(np.ascontiguousarray(x.reshape(-1, 1, 48, 48))).float() for x in (pred, target))
    runs = F.avg_pool2d(oriented_runs(torch.cat((p, t))), 6)
    return dict(component_mae=err.mean(axis=1), run_mae=(runs[:len(p)]-runs[len(p):]).abs().mean((1,2,3)).numpy())


def check_continuity(metrics, parent, keep, settings, updated, reason):
    a, b = metrics['total'], parent['total']
    if a['component_mae'] > b['component_mae'] + 1e-7:
        keep = False
        updated = settings.copy()
        updated['lr'] *= .65
        updated['continuity'] = min(3., settings['continuity'] * 1.2)
        reason = '墨迹连通分量误差增大，回退并收小步长'
    if keep and a['run_mae'] > b['run_mae']:
        updated['continuity'] = min(3., settings['continuity'] * 1.15)
    return keep, updated, reason
