import importlib, traceback
modules = [
    'cv2','numpy','visual_assistant.camera.sources','visual_assistant.config',
    'visual_assistant.detection.depth','visual_assistant.detection.detector',
    'visual_assistant.groq_client','visual_assistant.speech.stt','visual_assistant.speech.tts',
    'visual_assistant.targets','visual_assistant.triggers.hotkeys','visual_assistant.utils','visual_assistant.vision.person_id'
]
for m in modules:
    print('\nIMPORTING', m)
    try:
        importlib.import_module(m)
        print('OK', m)
    except Exception:
        traceback.print_exc()
        break
print('\nDone')
