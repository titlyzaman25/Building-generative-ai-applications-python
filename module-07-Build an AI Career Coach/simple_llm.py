# Import necessary packages
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.foundation_models.schema import TextChatParameters

# Model and project settings
model_id = "mistralai/mistral-small-3-1-24b-instruct-2503"

# Set credentials to use the model
credentials = Credentials(
    url="https://us-south.ml.cloud.ibm.com"
)

# Set necessary parameters
params = TextChatParameters()

# Project ID provided by Skills Network
project_id = "skills-network"

# Initialize the model
model = ModelInference(
    model_id=model_id,
    credentials=credentials,
    project_id=project_id,
    params=params
)

# Your question
prompt_txt = "How to be a good Data Scientist?"

# Create the chat messages
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": prompt_txt
            }
        ]
    }
]

# Generate a response
generated_response = model.chat(messages=messages)

# Extract the generated text
generated_text = generated_response["choices"][0]["message"]["content"]

# Print the response
print(generated_text)