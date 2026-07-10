__all__ = [
    "MuseAMR",
    "MuseAMRPE",
    "MuseAMRModule",
    "MuseAMRDataset",
    "create_dataloader",
    "museamr_collate_fn",
    "load_museamr_checkpoint",
]


def __getattr__(name):
    if name == "MuseAMR":
        from .model import MuseAMR

        return MuseAMR
    if name == "MuseAMRPE":
        from .model_pe import MuseAMRPE

        return MuseAMRPE
    if name == "MuseAMRModule":
        from .module import MuseAMRModule

        return MuseAMRModule
    if name in {"MuseAMRDataset", "create_dataloader", "museamr_collate_fn"}:
        from . import data

        return getattr(data, name)
    if name == "load_museamr_checkpoint":
        from .artifacts import load_museamr_checkpoint

        return load_museamr_checkpoint
    raise AttributeError(name)
