"""Download the model weights into the local Hugging Face cache from official upstream repos.

Ungated repos:
  - speridlabs/idol (Idol weights)
  - stabilityai/TripoSR (TripoSR weights)

Gated upstream repos (Idol's image encoders):
  - facebook/dinov3-vith16plus-pretrain-lvd1689m (Meta DINOv3 ViT-H+/16)
  - black-forest-labs/FLUX.2-dev (vae/ subfolder only)

Accept the upstream licenses on Hugging Face and authenticate via `huggingface-cli login`
or `HF_TOKEN=<token>` before running this script.
"""
import sys

from huggingface_hub import snapshot_download
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError

GATED_REPOS = [
    ('facebook/dinov3-vith16plus-pretrain-lvd1689m', None),
    ('black-forest-labs/FLUX.2-dev', ['vae/*']),
]


def main():
    print(snapshot_download('speridlabs/idol', allow_patterns=['config.json', '*.safetensors']))
    print(snapshot_download('stabilityai/TripoSR'))
    for repo_id, allow_patterns in GATED_REPOS:
        try:
            print(snapshot_download(repo_id, allow_patterns=allow_patterns))
        except (GatedRepoError, HfHubHTTPError) as exc:
            sys.exit(
                f'Failed to download gated repo {repo_id}: {exc}\n'
                f'Accept the license at https://huggingface.co/{repo_id} and authenticate via '
                '`huggingface-cli login` or set HF_TOKEN.'
            )


if __name__ == '__main__':
    main()
