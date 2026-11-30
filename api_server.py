import base64
import io
import os
import sys
import urllib.request
from datetime import datetime
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from deep_translator import GoogleTranslator

src_path = "/content/diffusers/src"
if os.path.exists(src_path):
    sys.path = [src_path
