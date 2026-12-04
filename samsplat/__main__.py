import argparse
import os

import uvicorn

parser = argparse.ArgumentParser(prog="samsplat", description="SAMSplat Studio")
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=7860)
parser.add_argument("--data-dir", default="./.samsplat-data")
args = parser.parse_args()

os.environ["SAMSPLAT_DATA_DIR"] = os.path.abspath(args.data_dir)
from samsplat.app import app  # imported after the env var is set

uvicorn.run(app, host=args.host, port=args.port)
