import os
import requests

run_gcode_desc = {
        'type': 'function',
        'function': {
          'name': 'run_gcode',
          'description': 'Run a gcode on the machine, only when the user asks for it',
          'parameters': {
            'type': 'object',
            'properties': {
              'gcode': {
                'type': 'string',
                'description': 'Gcode to run',
              },
            },
            'required': ['gcode'],
          },
        },
      }

def run_gcode( gcode: str):
# Define the URL and payload
  url = "http://192.168.50.141"
  payload = {"script": gcode}  # This is equivalent to -d "script=M112" in cURL

  # Send the POST request
  try:
      response = requests.post(url, data=payload)

      # Check the response
      if response.status_code == 200:
          print("Command sent successfully!")
          print("Response:", response.text)
          return f'{gcode} has been run'
      else:
          print(f"Failed to send command. Status code: {response.status_code}")
          print("Response:", response.text)
  except Exception as e:
      print(f"An error occurred: {e}")

  
desc_gcode_desc = {
        'type': 'function',
        'function': {
          'name': 'desc_gcode',
          'description': 'Show on the screen some infos about the gcode',
          'parameters': {
            'type': 'object',
            'properties': {
              'gcode': {
                'type': 'string',
                'description': 'Gcode to describe',
              },
            },
            'required': ['gcode'],
          },
        },
      }
  
def desc_gcode(gcode:str):
  print(gcode)
  return "Des informations génériques sur le gcode ont été affiché  sur l'écran pour l'utilisateur. Tu dois cependant quand même l'expliquer à l'utilisateur, sans rentrer dans trop de détails."

M84_desc = {
        'type': 'function',
        'function': {
          'name': 'M84',
          'description': 'stops all motors',
          'parameters': {
            'type': 'object',
            'properties': {
            },
            'required': [],
          },
        },
      }

def M84():
  run_gcode(M84)

# Create the tool list
tool_list = [(run_gcode_desc,   run_gcode), (desc_gcode_desc, desc_gcode), (M84_desc, M84)]