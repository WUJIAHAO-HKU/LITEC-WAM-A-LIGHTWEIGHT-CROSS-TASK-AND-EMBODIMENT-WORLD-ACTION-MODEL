"""Raw-RGB single-task fine-tuning helpers. No robot I/O or deployment hooks."""
import torch


def trainable_groups(model, lr=3e-6, visual_lr_scale=.2):
    """Unfreeze USED vision, fusion, temporal, expert/router and policy modules.

    Unused legacy decoder/language/heads and the fixed native coordinate codec
    are excluded, not silently counted as trained parameters.
    """
    model.requires_grad_(False)
    groups = {name: [] for name in ('visual', 'temporal_fusion', 'dynamics', 'action_context')}
    prefixes = ('base.backbone.visual.', 'base.backbone.view_fusion.', 'base.backbone.temporal.',
                'base.backbone.dynamics.', 'base.backbone.step_embedding')
    for name, p in model.named_parameters():
        if name.startswith(('base.world_adapter.', 'base.action_codec.')):
            continue
        if name.startswith('base.backbone.') and not name.startswith(prefixes):
            continue
        p.requires_grad_(True)
        if name.startswith(prefixes[0]):
            group = 'visual'
        elif name.startswith(prefixes[1:3]):
            group = 'temporal_fusion'
        elif name.startswith(prefixes[3:]):
            group = 'dynamics'
        else:
            group = 'action_context'
        groups[group].append(p)
    multipliers = dict(visual=visual_lr_scale, temporal_fusion=.5, dynamics=.5, action_context=1.)
    return [dict(params=ps, lr=lr * multipliers[name], name=name) for name, ps in groups.items() if ps]


def encode_rgb(model, rgb):
    if rgb.ndim != 6 or rgb.shape[2:] != (2, 3, 64, 64):
        raise ValueError('Expected [batch, history, 2, 3, 64, 64] physical-view RGB')
    b, c = rgb.shape[:2]
    pixels = rgb.reshape(-1, 3, 64, 64).float() / 127.5 - 1
    grid = model.base.backbone.visual.net(pixels)
    mean = grid.mean((-2, -1))
    # Match the pre-existing fp16 centered spatial cache, including its rounding.
    spatial = (grid - mean[..., None, None]).half().float()
    return mean.reshape(b, c, 2, -1), spatial.reshape(b, c, 2, -1, 4, 4)


def forward_rgb(model, rgb, state, task, timing, feedback=True):
    visual, spatial = encode_rgb(model, rgb)
    action, out = model(visual, state, task, spatial, timing)
    if not feedback:
        # Inference intervention only: remove world contribution without
        # importing a different checkpoint or future measured observations.
        changed = {**out, 'condition': model.base.feedback_norm(out['context'])}
        action = model.base.flow_prediction(changed)
    return action, out, visual


def task_pairs(pairs, episodes, review, horizon):
    # Covers all command/future labels, never just the anchor frame.
    return [(i, t) for i, t in pairs if t + horizon < review['episodes'][episodes[i]['recording']]['stop_exclusive']]


def phase_sample(buckets, count, rng):
    episodes = sorted(buckets)
    selected = []
    for _ in range(count):
        ep = episodes[int(rng.integers(len(episodes)))]
        entry = buckets[ep]
        # 50% visually reviewed interaction, 25% command transitions,
        # 25% all valid windows (including preparation and retraction).
        choice = rng.random()
        key = 'interaction' if choice < .5 else ('transition' if choice < .75 else 'all')
        pool = entry[key] or entry['all']
        selected.append(pool[int(rng.integers(len(pool)))])
    return selected


def augment_views(rgb, rng):
    """History-consistent view-specific exposure/crop jitter; no wrap-around.

    Labels are unchanged. Pixel crop invariance is NOT an assertion of
    invariance to moving a physical camera arbitrarily in 3D.
    """
    images = rgb.float()
    result = []
    for sample in images:
        views = []
        for view in range(2):
            source = sample[:, view]
            # Some views remain clean so sensitivity of each camera can improve.
            if rng.random() < .25:
                views.append(source)
                continue
            gain = float(rng.uniform(.75, 1.25))
            dx, dy = rng.integers(-2, 3, size=2)
            padded = torch.nn.functional.pad(source, (2, 2, 2, 2), mode='replicate')
            shifted = padded[:, :, 2 + dy:2 + dy + 64, 2 + dx:2 + dx + 64]
            views.append((shifted * gain).clamp(0, 255))
        result.append(torch.stack(views, 1))
    return torch.stack(result)
