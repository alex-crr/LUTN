#from openai import OpenAI
import ollama
import time
from pygame import mixer
import os
import tools
from typing import List, Dict, Any, Callable, Optional
#from RealtimeTTS import TextToAudioStream, SystemEngine, AzureEngine


# Global variable to store conversation history
conversation_history = []
memory: List[Dict[str, Any]] = []
model = 'Minifab'
tool_list = tools.tool_list

def prompt(text: str) -> str:
        memory.append({'role': 'user', 'content': text})
        response = ollama.chat( model=model, messages=memory, tools= [tool[0] for tool in tool_list])
        memory.append({'role': 'assistant', 'content': response['message']['content']})
        
        # Check if the model decided to use the provided function //debugging purposes
        if not response['message'].get('tool_calls'):
            #print("The model didn't use the function. Its response was:")
            return response['message']['content']
        
        # Process function calls made by the model
        if response['message'].get('tool_calls'):
            available_functions = {}
            for tool in tool_list:
                #print(f'functions accessible: {tool[0]['function']['name']}')
                available_functions.update({tool[0]['function']['name']: tool[1]})
                
            for tool in response['message']['tool_calls']:
                #print(available_functions[tool['function']['name']])
                function_to_call: Callable = available_functions[tool['function']['name']]
                #if function_to_call.__name__ == 'run_query': #find a way for this to not be ifs but rather modular statement
                '''function_response: str = function_to_call(tool['function']['arguments']['query'])'''
                function_args = tool['function']['arguments']
                function_response: str = function_to_call(**function_args)
                memory.append(
                    {
                    'role': 'tool',
                    'content': function_response,
                    }
                )
                    
        final_response: Dict[str, Any] = ollama.chat(model=model, messages=memory)
        memory.append({'role': 'assistant', 'content': final_response['message']['content']})
        return final_response['message']['content']

#def generate_tts(sentence, speech_file_path):
    #response = client.audio.speech.create(model="tts-1", voice="echo", input=sentence)
     #response.stream_to_file(speech_file_path)
    #return str(speech_file_path)

def play_sound(file_path):
    mixer.music.load(file_path)
    mixer.music.play()

#def TTS(text):
 #   speech_file_path = generate_tts(text, "speech.mp3")
  #  play_sound(speech_file_path)
   # while mixer.music.get_busy():
    #    time.sleep(1)
    #mixer.music.unload()
    #os.remove(speech_file_path)
    #return "done"
    
#def TTS(text):
 #   voice = GTTSVoice(speed_increase=1.3, language="fr")
  #  engine = GTTSEngine(voice)
   # stream = TextToAudioStream(engine)
   # stream.feed(text)
    #stream.play_async()
    
    