"""
Fashion MNIST Classifier - Gradio Web App (runs INSIDE Google Colab)
-----------------------------------------------------------------------
No local installation needed! This runs entirely in Colab and gives
you a public shareable link to a live web app.

How to use:
1. Run your fashion_mnist_classification.py script first in Colab
   (so the model is trained and available as `model` in memory)
2. In a NEW cell in the same Colab notebook, run:
     !pip install gradio
3. Then paste and run this entire script in another new cell
4. It will print a public URL (like https://xxxxx.gradio.live)
   - Click it to open your web app in a new tab
   - Anyone with the link can use it too (great for showing your teacher/class)
"""

import gradio as gr
import numpy as np
from PIL import Image

class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

def classify_image(image):
    # image comes in as a PIL Image from Gradio
    img = image.convert('L').resize((28, 28))
    img_array = np.array(img).astype("float32") / 255.0
    img_array = 1.0 - img_array  # invert colors to match training data
    img_array = np.expand_dims(img_array, axis=(0, -1))

    prediction = model.predict(img_array)[0]

    # Gradio's Label output wants a dictionary of {class_name: confidence}
    results = {class_names[i]: float(prediction[i]) for i in range(10)}
    return results

demo = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="pil", label="Upload a clothing image"),
    outputs=gr.Label(num_top_classes=5, label="Prediction"),
    title="👕 Fashion MNIST Classifier",
    description="Upload a photo of a clothing item (shirt, shoe, bag, etc.) and the model predicts its category.",
)

# share=True gives you a public link that works from any device/browser
demo.launch(share=True)
