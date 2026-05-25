import gradio as gr
from PIL import Image
from transformers import AutoProcessor, BlipForConditionalGeneration

# Load model
processor = AutoProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

def generate_caption(image):
    inputs = processor(images=image, return_tensors="pt")

    output = model.generate(
        **inputs,
        max_new_tokens=30
    )

    caption = processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return caption

# Custom CSS
custom_css = """
body {
    background-color: #0f172a;
}

.gradio-container {
    max-width: 900px !important;
    margin: auto;
}

h1 {
    text-align: center;
    color: white;
}

footer {
    display: none !important;
}
"""

with gr.Blocks(
    css=custom_css,
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown("# AI Image Caption Generator")

    with gr.Row():

        with gr.Column():
            image_input = gr.Image(
                type="pil",
                sources=["upload"],  # only upload button
                label="Upload Image"
            )

            generate_btn = gr.Button(
                "Generate Caption"
            )

        with gr.Column():
            output = gr.Textbox(
                label="Generated Caption",
                lines=4
            )

    generate_btn.click(
        fn=generate_caption,
        inputs=image_input,
        outputs=output
    )

demo.launch(
    server_name="0.0.0.0",
    server_port=7860
)