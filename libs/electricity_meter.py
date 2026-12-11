
# import libaries
from datetime import datetime
import numpy as np
import urllib.request
import cv2
import time
import requests
import json
import logging
from array import array
import logging.config
import base64
import struct
import binascii
import os

def prepareAiPalyoad(model, pictures):

    message = {
        "model": model,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": "You are an electricity meter display pattern detection assistant. Analyze each provided image independently. For every image, determine whether the display shows only digits of 8, regardless of the number of digits. Return true if the display shows only digits of 8, otherwise return false. Return exactly one result for every provided image. Preserve the original image indices. Do not extract meter readings. Do not evaluate image quality. Do not omit any image."
            }
        ],
        "format": {
            "type": "object",
            "properties": {
                "results": {
                    "type": "array",
                    "minItems": len(pictures),
                    "maxItems": len(pictures),
                    "items": {
                        "type": "object",
                        "properties": {
                            "image_index": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": len(pictures) - 1
                            },
                            "test_pattern": {
                                "type": "boolean"
                            }
                        },
                        "required": [
                            "image_index",
                            "test_pattern"
                        ],
                        "additionalProperties": False
                    }
                }
            },
            "required": ["results"],
            "additionalProperties": False
        },
        "options": {
            "temperature": 0,
            "num_ctx": 8192
        }
    }

    for index, image in enumerate(pictures):
        message["messages"].append({
            "role": "user",
            "content": f"Image index: {index}",
            "images": [image]
        })

    message["messages"].append({
        "role": "user",
        "content": "Analyze all provided images and determine whether each image displays only digits of 8. Return one result for every image."
    })

    return message

def capturePictures(slamping, frequencyInSec, url, cashFoleder):

    i = 1
    images = []

    for i in range(slamping):
        i = i + 1

        fileName = cashFoleder + "/result_" + str(i) + ".jpg"
        fileName64 = cashFoleder + "/example_" + str(i) + ".b64"

        with urllib.request.urlopen(url) as resp:

            capturedImage = np.asarray(
                bytearray(resp.read()), dtype="uint8"
            )

            capturedImage = cv2.imdecode(
                capturedImage, cv2.IMREAD_COLOR
            )

            if capturedImage is None:
                logging.error("Image decoding failed.")
                return False

            # ROI cropping
            #capturedImage = capturedImage[440:690, 820:1300]

            height, width = capturedImage.shape[:2]

            center = (width / 2, height / 2)

            rotationMatrix = cv2.getRotationMatrix2D(
                center, 10, 1.0
            )

            capturedImage = cv2.warpAffine(
                capturedImage,
                rotationMatrix,
                (width, height)
            )
            capturedImage = capturedImage[400:800, 750:1600]

            if capturedImage.size == 0:
                logging.error("Image cropping failed.")
                return False

            # Grayscale conversion
            capturedImage = cv2.cvtColor(
                capturedImage, cv2.COLOR_BGR2GRAY
            )

            # Contrast enhancement
            clahe = cv2.createCLAHE(
                clipLimit=3.0,
                tileGridSize=(8, 8)
            )

            capturedImage = clahe.apply(capturedImage)

            # Save processed image for debugging
            cv2.imwrite(fileName, capturedImage)

            # JPEG encoding
            success, encodedImage = cv2.imencode(
                ".jpg", capturedImage
            )

            if not success:
                logging.error("JPEG encoding failed.")
                return False

            # Base64 encoding
            base64_output = base64.b64encode(
                encodedImage.tobytes()
            ).decode("utf-8")

            logging.info(
                "Captured picture " + str(i) + " from " + str(slamping)
            )

            images.append(base64_output)

        # Debugging for Base64 decode
        with open(fileName64, "w") as file:
            file.write(base64_output)

        time.sleep(frequencyInSec)

    # Base64 validation
    for item in images:
        try:

            base64.b64decode(item, validate=True)
        except (binascii.Error, ValueError, TypeError):
            logging.error("Capture was not successful. Creating payload for sending to analyze.")
            return False

    return images


def analyzePictures(pictures, model , OLLAMA_URL):

    payload = prepareAiPalyoad(model, pictures)
    #print(json.dumps(payload, indent=4))

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=120
    )
    #print(response.status_code)
    #print(response.text)
    response.raise_for_status()
    #print(json.dumps(response.json(), indent=2))
    aiResponse = response.json()
    aiContent = json.loads(aiResponse["message"]["content"])
    results = aiContent["results"]
    validPictures = []
    for result in results:
        if result["test_pattern"] is False:
            index = result["image_index"]
            validPictures.append(pictures[index])
    #print(json.dumps(response.json(), indent=2))
    return validPictures

def prepareMeterReadingPayload(model, validPictures):

    message = {
        "model": model,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an electricity meter reading assistant. "
                    "Read the numerical value displayed on the electricity meter. "
                    "Preserve all leading zeros. "
                    "Do not guess missing or unreadable digits. "
                    "If the meter reading is not clearly readable, "
                    "return valid as false and reading as null."
                )
            },
            {
                "role": "user",
                "content": "What numerical value is displayed on the electricity meter?",
                "images": [validPictures[0]]
            }
        ],
        "format": {
            "type": "object",
            "properties": {
                "valid": {
                    "type": "boolean"
                },
                "reading": {
                    "type": ["string", "null"]
                }
            },
            "required": ["valid", "reading"],
            "additionalProperties": False
        },
        "options": {
            "temperature": 0,
            "num_ctx": 8192
        }
    }

    return message


def main(host, OLLAMA_URL, model):

    logger = logging.getLogger(__name__)
    slamping = 5
    frequencyInSec = 2

    maxAttempts = 5
    attemptCount = 0
    resultFound = False

    cashFoleder = "./tmp"
    os.makedirs(cashFoleder, exist_ok=True)

    url = f"http://{host}/capture"

    pictures = capturePictures(slamping , frequencyInSec , url , cashFoleder)

    while attemptCount < maxAttempts and not resultFound:

        attemptCount += 1
        validPictures = analyzePictures(pictures, model, OLLAMA_URL)
        logging.info("Capture was successful. Creating payload for sending to analyze.")

        if validPictures:
            logging.info("Forwarding valid pictures to the next prompt.")
            #print(validPictures)
            resultFound = True
        else:
            pictures = []
            logging.info("No valid picture found! Retrying capture..." + str(attemptCount) + "/" + str(maxAttempts))
            pictures = capturePictures(slamping , frequencyInSec , url , cashFoleder)
    if resultFound:

        payload = prepareMeterReadingPayload(model, validPictures)

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        aiResponse = response.json()
        aiContent = json.loads(aiResponse["message"]["content"])

        if aiContent["valid"] and aiContent["reading"]:
            result = {
                "answer": "The current electricity meter reading is " + aiContent["reading"]  + " kWh",
                "result": aiContent["reading"],
                "image": validPictures[0]
            }
        else:
            result = {
                "answer": "Oops! Something went wrong. Please try again.",
                "result": None
            }

    else:
        result = {
            "answer": "Oops! Something went wrong. Please try again.",
            "result": None
        }

    return result

if __name__ == "__main__":
    result = main(os.environ["ELECTRICITY_IP"])
    print(json.dumps(result, indent=2))


