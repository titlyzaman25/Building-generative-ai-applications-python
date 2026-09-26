# Import necessary packages
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.foundation_models.schema import TextChatParameters
import gradio as gr

# Model and project settings
model_id = "mistralai/mistral-small-3-1-24b-instruct-2503"
project_id = "skills-network"

# Set credentials to use the model
credentials = Credentials(
    url="https://us-south.ml.cloud.ibm.com"
)

# Generation parameters
params = TextChatParameters(
    temperature=0.7,
    max_tokens=512
)

# Initialize the model
model = ModelInference(
    model_id=model_id,
    credentials=credentials,
    project_id=project_id,
    params=params
)


# Function to polish the resume
def polish_resume(position_name, resume_content, polish_prompt=""):

    # If the user provides specific instructions
    if polish_prompt and polish_prompt.strip():
        prompt_use = (
            f"Given the resume content: '{resume_content}', "
            f"polish it based on the following instructions: "
            f"{polish_prompt} for the {position_name} position."
        )

    # Otherwise use the default polishing instructions
    else:
        prompt_use = (
            f"Suggest improvements for the following resume content: "
            f"'{resume_content}' to better align with the requirements "
            f"and expectations of a {position_name} position. "
            f"Return the polished version, highlighting necessary "
            f"adjustments for clarity, relevance, and impact in "
            f"relation to the targeted role."
        )

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": prompt_use
                }
            ]
        }
    ]

    # Generate a response
    generated_response = model.chat(messages=messages)

    # Extract generated text
    generated_text = generated_response["choices"][0]["message"]["content"]

    return generated_text


# Create Gradio interface
resume_polish_application = gr.Interface(
    fn=polish_resume,
    flagging_mode="never",
    inputs=[
        gr.Textbox(
            label="Position Name",
            placeholder="Enter the name of the position..."
        ),
        gr.Textbox(
            label="Resume Content",
            placeholder="Paste your resume content here...",
            lines=20
        ),
        gr.Textbox(
            label="Polish Instruction (Optional)",
            placeholder="Enter specific instructions or areas for improvement (optional)...",
            lines=2
        ),
    ],
    outputs=gr.Textbox(label="Polished Content"),
    title="Resume Polish Application",
    description=(
        "This application helps you polish your resume. "
        "Enter the position you want to apply for, your resume "
        "content, and specific instructions or areas for improvement "
        "to get a polished version."
    )
)

# Launch the application
resume_polish_application.launch()