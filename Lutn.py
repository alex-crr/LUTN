from RealtimeSTT import AudioToTextRecorder
import assist_local as assist
import time
#import tools

if __name__ == '__main__':
    print("Initializing Lutin...")
    Verbal = False
    if Verbal : recorder = AudioToTextRecorder(spinner=True, model="medium", language="fr", post_speech_silence_duration =0.4, silero_sensitivity = 0.4)
    hot_words = ["jarvis", 'hey', 'hi', 'hello']
    skip_hot_word_check = True # implémenter un timer si pas d'interactions le réactiver
    print("Say something...")
    while True:
        current_text = recorder.text() if Verbal else input("User: ")
        print(current_text)
        #if any(hot_word in current_text.lower() for hot_word in hot_words) or skip_hot_word_check:
        #make sure there is text
        if current_text:
            if Verbal: 
                recorder.stop()
            response = assist.prompt(current_text)
            #assist.TTS(response)
            print("LUTN: " + response)
            skip_hot_word_check = True if "?" in response else False
            
            if Verbal: 
                recorder.start()
