# Video Script: EEG-Based Detection of Parkinson's Disease

**[Slide 1: Title]**

Hello everyone. We are Chinmay Patil, Mrunal Gurhale and Kartik Jadhav, and this is our project: EEG-Based Detection of Parkinson's Disease. Parkinson's affects about 8.5 million people worldwide. We asked whether a few minutes of resting brain activity, recorded with EEG, can tell a Parkinson's patient apart from a healthy person.

**[Slide 2: The problem]**

There is no blood test or scan that confirms Parkinson's. Doctors diagnose it from symptoms like tremor and slow movement, and even specialists are wrong 10 to 20 percent of the time. EEG is cheap and painless, and in Parkinson's the brain's rhythms are known to slow down. Many EEG studies claim over 90 percent accuracy, but often because the model learns the hospital or sees the same person in training and testing. We designed our project to avoid that. We used three public datasets: 228 people, 138 with Parkinson's and 90 healthy controls.

**[Slide 3: The pipeline]**

Our pipeline has six steps. First, we keep the 30 channels all three datasets share. Second, we filter the signal and remove eye blinks with ICA. Third, we cut it into 4-second windows and drop noisy ones. Fourth, we extract 360 features per window, including band power, slowing ratios, signal complexity and the slope of background activity. Fifth, we train logistic regression, an SVM and a random forest. Sixth, we evaluate them, keeping each person entirely in training or testing. We also train on two datasets and test on the third, so the model faces a hospital it has never seen.

**[Slide 4: Results]**

Logistic regression reaches 69 percent balanced accuracy in cross-validation and 73.5 percent on the unseen hospital, so it is our final model. Always guessing the majority class gives only 61 percent. When we shuffled the labels 200 times, random models averaged 49 percent, so our result is significant, with p = 0.01.

**[Slide 5: Can we trust it?]**

We also checked for shortcuts. The model can barely tell which hospital a recording came from, and age and sex alone reach only 54 percent. It relies most on signal power, background slope and alpha rhythm over the back of the head, which matches the known brain slowing in Parkinson's.

**[Slide 6: Live demo. Switch to the terminal.]**

Now let's run it on a single patient's raw recording.

> Type and press Enter:
> `python scripts/predict_patient.py --eeg ds002778/sub-pd3/ses-off/eeg/sub-pd3_ses-off_task-rest_eeg.bdf --age 67 --sex M`

The script runs our full pipeline: cleaning, blink removal, windowing and features, then our trained model.

> Output appears: Mean P(Parkinson's): 0.616 · Prediction: Parkinson's (PD)

It gives a 62% probability of Parkinson's, which is correct for this patient.

> Type and press Enter:
> `python scripts/predict_patient.py --eeg ds002778/sub-hc1/ses-hc/eeg/sub-hc1_ses-hc_task-rest_eeg.bdf`

> Output appears: Mean P(Parkinson's): 0.015 · Prediction: Healthy Control (HC)

For a healthy volunteer, the probability is just 1.5%, so it predicts healthy.

**[Slide 7: Conclusion]**

To conclude, resting EEG can separate Parkinson's patients from healthy people, reaching 73.5 percent on a hospital the model never saw. What it learned matches known Parkinson's brain slowing, and our strict evaluation keeps the numbers honest. With more data, EEG could become a cheap tool to support early Parkinson's screening. Thank you.
