# To call watsonx's LLM, we need to import the library of IBM watsonx.ai
from ibm_watsonx_ai.foundation_models.utils.enums import ModelTypes
from ibm_watsonx_ai.foundation_models import ModelInference
# Define the model parameters
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from ibm_watsonx_ai.foundation_models.utils.enums import DecodingMethods
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models.schema import TextChatParameters

# placeholder for Watsonx_API and Project_id incase you need to use the code outside this environment
# API_KEY = "Your WatsonX API"
PROJECT_ID= "skills-network"

# Define the credentials 
credentials = Credentials(
    url="https://us-south.ml.cloud.ibm.com"
    # api_key=API_KEY
)
	
# Specify model_id that will be used for inferencing
model_id = "mistralai/mistral-medium-2505"

parameters = TextChatParameters(
    temperature=0,
    max_tokens=1024
)

# Define the LLM

model = ModelInference(
    model_id=model_id,
    params=parameters,
    credentials=credentials,
    project_id=PROJECT_ID
)
def speech_to_text(audio_binary):
    return None

def text_to_speech(text, voice=""):
    return None

def watsonx_process_message(user_message):
     prompt = f"""
    Translate the following English sentence into Spanish. 
    Reply ONLY with the translation, no explanations, no formatting, no extra text.

    English: {user_message}
    Spanish:
    """

    messages = [{"role": "user", "content": prompt}]
    response = model.chat(messages=messages)
    response_text = response["choices"][0]["message"]["content"]
    print("watsonx response:", response_text)
    return response_text.strip()

