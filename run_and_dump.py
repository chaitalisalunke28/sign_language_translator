import traceback
import runpy
import json

try:
    runpy.run_path('scripts/realtime_prediction.py')
except Exception as e:
    with open('error.json', 'w') as f:
        json.dump(traceback.format_exc(), f)
