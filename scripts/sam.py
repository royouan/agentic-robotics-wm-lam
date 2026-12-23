import os, sys
sys.path.insert(0, os.environ["GUAVA_REPO"])
from functools import partial
import sam3.model_builder as m
m.build_sam3_image_model = partial(m.build_sam3_image_model, checkpoint_path=os.environ["SAM3_CKPT"], load_from_HF=False)
from guava.scripts.sam3_server import main
main(port=int(os.environ.get("SAM_PORT", 8414)))
