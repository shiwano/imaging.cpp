import hashlib
import subprocess
import tempfile
from pathlib import Path
from urllib.request import urlopen

upstream = Path(__file__).resolve().parent / "upstream"
repositories = {
    "sea_raft": ("princeton-vl/SEA-RAFT", "9137517ba24e628442aec097d3afe71d03503b75"),
    "SwinIR": ("JingyunLiang/SwinIR", "6545850fbf8df298df73d81f3e8cba638787c8bd"),
    "IQA-PyTorch": (
        "chaofengc/IQA-PyTorch",
        "0fdf6d5b12b2e536e81331b2aa066ccb02db3d9c",
    ),
    "matanyone2": ("pq-yang/MatAnyone2", "0079197acd6d16a741f71558809c06c586c579e0"),
    "DDColor": ("piddnad/DDColor", "2adb63f2656ac41cbdf7b894cddd94121a3faf13"),
    "co-tracker": (
        "facebookresearch/co-tracker",
        "82e02e8029753ad4ef13cf06be7f4fc5facdda4d",
    ),
    "videoprism": (
        "google-deepmind/videoprism",
        "4f831e332b80d6e77bdd43882206f23aba2a67a7",
    ),
    "vda": (
        "DepthAnything/Video-Depth-Anything",
        "4f5ae23172ba60fd7bc11ef671cca678842c7072",
    ),
    "bytetrack": (
        "FoundationVision/ByteTrack",
        "d1bf0191adff59bc8fcfeaa0b33d3d1642552a99",
    ),
    "rife": ("hzwer/Practical-RIFE", "bbfd2ea90910789a860ea3e2b32a240cd577b75e"),
    "transnetv2": ("soCzech/TransNetV2", "85cef72af9a916bdfd7cc94a670c9cdfbf12d1ed"),
    "real_cugan": ("bilibili/ailab", "2799af78ef105b414cc4b796c67c8511acdcdf6f"),
    "controlnet_aux": (
        "Fannovel16/comfyui_controlnet_aux",
        "31f5a0558a8453ba1305d5fc10b4f75ed8f82b7c",
    ),
    "sam2": ("facebookresearch/sam2", "2b90b9f5ceec907a1c18123530e92e794ad901a4"),
    "moge": ("microsoft/MoGe", "7ff472ddecc2f05fa2efc5396337b3e0de5f7247"),
    "da3": (
        "ByteDance-Seed/Depth-Anything-3",
        "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4",
    ),
    "utils3d": (
        "EasternJournalist/utils3d-moge",
        "62f09d58509485564e24d5d9f6aac9ee9ebc0c37",
    ),
    "flex": ("JeffreyXiang/FlexGEMM", "b2fadb29d41846c7981ade6801ffc689fae119cf"),
    "realesrgan": ("xinntao/Real-ESRGAN", "a4abfb2979a7bbff3f69f58f58ae324608821e27"),
}

config_hash = "e7b8c2a74f6cea6a59553d517f71d47f2c1d90e670a13416af17c25fe2f3dc52"
matte = {
    "PramaLLC/BEN2": (
        "e48a20765fb421d19dcdb0bf3cc61e802ca5ec8f",
        {"BEN2.py": "16e6132faefc112ea97072b93df40c847a33aad7c04a2e578b417e9ebb6094a7"},
    ),
    "ZhengPeng7/BiRefNet": (
        "ee8863f3d5a45cee9a24359528309b5b8b8ced06",
        {
            "birefnet.py": "208771ae626f653d64128fbf2d6ac9f8e645c5cc5e286258a73ec3322bbfe5ef",
            "BiRefNet_config.py": config_hash,
        },
    ),
    "ZhengPeng7/BiRefNet-matting": (
        "8f8a4ff740900da6d8115ebff754bb4daae2e4cd",
        {
            "birefnet.py": "2a45b4e0ece72d7c4212bca1a988e7d7e52bfe9f98ec59c58b8809c8a8b7a831",
            "BiRefNet_config.py": config_hash,
        },
    ),
    "ZhengPeng7/BiRefNet_lite": (
        "2ae66b9b0d60c56f52edeb37328a1fa5e425bfcc",
        {
            "birefnet.py": "af8568b5be406bf4d2a68a7ed6d72e40f73b37a1fb6fc9ebd71b5b3cbcd069c9",
            "BiRefNet_config.py": config_hash,
        },
    ),
}


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def checkout(path, repo, revision):
    if path.exists():
        if not (path / ".git").exists():
            raise ValueError(f"Expected a Git checkout at {path}")
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=path, text=True
        )
        if head.strip() != revision:
            raise ValueError(f"Expected {revision} at {path}, found {head.strip()}")
        if subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=path
        ):
            raise ValueError(f"Local changes in {path}")
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        clone = Path(temp) / path.name
        subprocess.run(["git", "init", "-q", clone], check=True)
        subprocess.run(
            ["git", "remote", "add", "origin", f"https://github.com/{repo}.git"],
            cwd=clone,
            check=True,
        )
        subprocess.run(
            ["git", "fetch", "--depth=1", "origin", revision], cwd=clone, check=True
        )
        subprocess.run(
            ["git", "checkout", "-q", "--detach", revision], cwd=clone, check=True
        )
        clone.rename(path)


def matte_source(repo, download=False):
    revision, files = matte[repo]
    directory = upstream / "matte" / Path(repo).name
    for name, digest in files.items():
        path = directory / name
        if download and not path.exists():
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=directory) as temp:
                target = Path(temp) / name
                with urlopen(
                    f"https://huggingface.co/{repo}/resolve/{revision}/{name}",
                    timeout=60,
                ) as response:
                    target.write_bytes(response.read())
                if sha256(target) != digest:
                    raise ValueError(f"Invalid download for {path}")
                target.rename(path)
        elif sha256(path) != digest:
            raise ValueError(f"Unexpected reference revision at {path}")
    return directory


def main():
    upstream.mkdir(exist_ok=True)
    for name, (repo, revision) in repositories.items():
        checkout(upstream / name, repo, revision)
    for repo in matte:
        matte_source(repo, download=True)


if __name__ == "__main__":
    main()
