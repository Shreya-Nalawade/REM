import os
import pickle

os.makedirs('models/output', exist_ok=True)
placeholder = {
    'info': 'placeholder fused ensemble',
    'models': [],
    'fusion_method': 'voting'
}
with open('models/output/rem_ensemble.pkl', 'wb') as f:
    pickle.dump(placeholder, f)
print('created models/output/rem_ensemble.pkl')
