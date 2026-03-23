"""Checkpoint regression tests for train_dimasr helpers."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.train.train_dimasr import _build_checkpoint_data, _load_pretrain_checkpoint


def _assert_same_state_dict(left, right):
    left_state = left.state_dict()
    right_state = right.state_dict()
    assert left_state.keys() == right_state.keys()
    for key in left_state:
        assert torch.equal(left_state[key], right_state[key])


def test_checkpoint_round_trip_restores_ordinal_head(tmp_path):
    encoder_src = torch.nn.Linear(3, 4)
    va_head_src = torch.nn.Linear(4, 2)
    ordinal_head_src = torch.nn.Linear(4, 3)

    ckpt_path = tmp_path / "checkpoint.pt"
    torch.save(
        _build_checkpoint_data(encoder_src, va_head_src, ordinal_head=ordinal_head_src),
        ckpt_path,
    )

    encoder_dst = torch.nn.Linear(3, 4)
    va_head_dst = torch.nn.Linear(4, 2)
    ordinal_head_dst = torch.nn.Linear(4, 3)

    load_status = _load_pretrain_checkpoint(
        ckpt_path=ckpt_path,
        encoder=encoder_dst,
        va_head=va_head_dst,
        device=torch.device("cpu"),
        ordinal_head=ordinal_head_dst,
    )

    assert load_status == "encoder_va_ordinal"
    _assert_same_state_dict(encoder_src, encoder_dst)
    _assert_same_state_dict(va_head_src, va_head_dst)
    _assert_same_state_dict(ordinal_head_src, ordinal_head_dst)


def test_checkpoint_load_warn_path_when_ordinal_missing(tmp_path):
    encoder_src = torch.nn.Linear(3, 4)
    va_head_src = torch.nn.Linear(4, 2)

    ckpt_path = tmp_path / "checkpoint.pt"
    torch.save(_build_checkpoint_data(encoder_src, va_head_src), ckpt_path)

    load_status = _load_pretrain_checkpoint(
        ckpt_path=ckpt_path,
        encoder=torch.nn.Linear(3, 4),
        va_head=torch.nn.Linear(4, 2),
        device=torch.device("cpu"),
        ordinal_head=torch.nn.Linear(4, 3),
    )

    assert load_status == "encoder_va_missing_ordinal"


def test_checkpoint_load_tolerates_ordinal_shape_mismatch(tmp_path):
    encoder_src = torch.nn.Linear(3, 4)
    va_head_src = torch.nn.Linear(4, 2)
    ordinal_head_src = torch.nn.Linear(4, 3)

    ckpt_path = tmp_path / "checkpoint.pt"
    torch.save(
        _build_checkpoint_data(encoder_src, va_head_src, ordinal_head=ordinal_head_src),
        ckpt_path,
    )

    load_status = _load_pretrain_checkpoint(
        ckpt_path=ckpt_path,
        encoder=torch.nn.Linear(3, 4),
        va_head=torch.nn.Linear(4, 2),
        device=torch.device("cpu"),
        ordinal_head=torch.nn.Linear(4, 4),
    )

    assert load_status == "encoder_va_ordinal_mismatch"
