import argparse
import os
import sys
from pathlib import Path

from .config import DEFAULT_CONFIG, load_config, server_arguments


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args()
    config = load_config(args.config)

    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu
    print(
        f"[demo] model={config.active_model} "
        f"config={config.active_configuration} gpu={config.gpu}",
        flush=True,
    )
    sglang = str(Path(sys.executable).with_name("sglang"))
    os.execv(sglang, [sglang, "serve", *server_arguments(config)])


if __name__ == "__main__":
    main()
