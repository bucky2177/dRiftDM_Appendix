# %%
import sys

sys.path.append("../../BayesFlow")
sys.path.append("../")


import os
if "KERAS_BACKEND" not in os.environ:
    # set this to "torch", "tensorflow", or "jax"
    os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


import keras

import bayesflow as bf

from dmc import dmc_helpers, DMC

# Load empirical data
data = pd.read_csv('./data.csv')

data_np = data.values
data_dict = {
    'rt': data_np[:, 1].reshape(93, 1000, 1),
    'accuracy': data_np[:, 2].reshape(93, 1000, 1),
    'conditions': data_np[:, 3].reshape(93, 1000, 1),
    'num_obs': np.ones((93, 1)) * 1000
}

for key, i in data_dict.items():
    print(f'{key}: {i.shape}')

# Set seed (must come BEFORE load_model)
keras.utils.set_random_seed(2026)

# Load trained estimator
approximator = keras.saving.load_model('../training_checkpoints/driftdm_uniform_priors_sdr_fixed.keras')

post_samples = approximator.sample(conditions = data_dict, num_samples=1000, method = 'euler')
samples_2d={k: v.flatten() for k, v in post_samples.items()}
        
data_samples=pd.DataFrame(samples_2d)
data_samples['participant']=np.repeat(np.arange(1,94), 1000)
data_samples.to_csv('./bf_samples_wrangle.csv', index=False)


# %%


# sample from the posterior
# post_samples2 = dmc_helpers.fit_empirical_data(data, approximator=approximator, id_label='participant', var_names=['rt', 'accuracy', "congruency"])
# save the samples
# post_samples2.to_csv('./bf_samples.csv', index=False)