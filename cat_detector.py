#!/usr/bin/env python3

import argparse
import time
import os
import sys
import random
import numpy as np
from PIL import Image
import ai_edge_litert.interpreter as litert

SCRIPT_PATH = os.path.abspath(__file__)
LABEL_FILE = os.path.join(os.path.dirname(SCRIPT_PATH), 'labels.txt')
INPUT_MEAN = 127.5
INPUT_STD = 127.5

VELA_MODEL = os.path.join(os.path.dirname(SCRIPT_PATH), 'mobilenet_v1_1.0_224_quant_vela.tflite')
ALT_MODEL = os.path.join(os.path.dirname(SCRIPT_PATH), 'mobilenet_v1_1.0_224_quant.tflite')
POOL_IMAGES = os.path.join(os.path.dirname(SCRIPT_PATH), 'pool')
EXT_DELEGATE = '/usr/lib/liblitert_ethosu_delegate.so'

def parse_arguments(parser):
    # Create mutually exclusive group for image and pool arguments
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        '-i',
        '--image',
        default=os.path.join(os.path.dirname(POOL_IMAGES), 'cat1.png'),
        help='image to be classified')
    group.add_argument(
        '-p',
        '--pool',
        action=argparse.BooleanOptionalAction,
        help='directory containing images to be classified')
    parser.add_argument(
        '-o',
        '--ext_delegate_options',
        help='external delegate options, \
              format: "option1: value1; option2: value2"')
    return parser.parse_args()

def load_labels():
  with open(LABEL_FILE, 'r') as f:
    return [line.strip() for line in f.readlines()]

def  check_image(image_path, pool):
    # Give priority to the specified pool
    if pool and os.path.exists(POOL_IMAGES):
        images = [f for f in os.listdir(POOL_IMAGES) if os.path.isfile(os.path.join(POOL_IMAGES, f))]
        if not images:
            print("No images found in pool directory!")
            sys.exit(1)
        selected_image = random.choice(images)
        return os.path.join(POOL_IMAGES, selected_image)
    elif os.path.exists(image_path):
        return image_path
    else:
        print("Image file not found!")
        sys.exit(1)

def parse_delegate_options(options_str):
    ext_delegate_options = {}
    if options_str is not None:
        options = options_str.split(';')
        for o in options:
            kv = o.split(':')
            if len(kv) == 2:
                ext_delegate_options[kv[0].strip()] = kv[1].strip()
            else:
                raise RuntimeError('Error parsing delegate option: ' + o)
    return ext_delegate_options

def load_delegate(ext_delegate_options):
    if os.path.exists(EXT_DELEGATE):
        return [litert.load_delegate(EXT_DELEGATE, ext_delegate_options)]
    return None

def check_model():
    if os.path.exists(VELA_MODEL):
        return VELA_MODEL
    elif os.path.exists(ALT_MODEL):
        return ALT_MODEL
    else:
        print("No model file found!")
        sys.exit(1)

def prepare_interpreter(ext_delegate):
    interpreter = litert.Interpreter(
        model_path=check_model(),
        experimental_delegates=ext_delegate)
    interpreter.allocate_tensors()
    return interpreter

def preprocess_image(image_path, input_details):
    height = input_details[0]['shape'][1]
    width = input_details[0]['shape'][2]
    img = Image.open(image_path).resize((width, height))
    input_data = np.expand_dims(img, axis=0)
    floating_model = input_details[0]['dtype'] == np.float32
    int8_model = input_details[0]['dtype'] == np.int8

    if int8_model:
        input_data = input_data - 128
        input_data = input_data.astype(np.int8)
    if floating_model:
        input_data = (np.float32(input_data) - INPUT_MEAN) / INPUT_STD
    return input_data, floating_model, int8_model

def run_inference(interpreter, input_details, input_data):
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()  # ignore the 1st invoke
    startTime = time.time()
    interpreter.invoke()
    finalTime = time.time() - startTime
    print("Inference time:", '%.1f' % (finalTime * 1000), "ms")
    return interpreter

def get_results(interpreter, output_details, int8_model):
    output_data = interpreter.get_tensor(output_details[0]['index'])
    if int8_model:
        output_data = output_data + 128
        output_data = output_data.astype(np.uint8)
    results = np.squeeze(output_data)
    return results

def print_and_exit(results, labels, image_file):
    top_k = results.argsort()[-5:][::-1]
    print("Processed {} file".format(image_file))
    for i in top_k:
        if 'cat' in labels[i].lower():
            print("\033[32mCat detected!\033[0m")
            sys.exit(0)
        else:
            print("No cat detected.")
            sys.exit(1)

def main():
    parser = argparse.ArgumentParser()
    args = parse_arguments(parser)
    ext_delegate_options = parse_delegate_options(args.ext_delegate_options)
    ext_delegate = load_delegate(ext_delegate_options)
    interpreter = prepare_interpreter(ext_delegate)
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    image_file = check_image(args.image, args.pool)
    input_data, floating_model, int8_model = preprocess_image(image_file, input_details)
    interpreter = run_inference(interpreter, input_details, input_data)
    results = get_results(interpreter, output_details, int8_model)
    labels = load_labels()
    print_and_exit(results, labels, image_file)

if __name__ == "__main__":
    main()

