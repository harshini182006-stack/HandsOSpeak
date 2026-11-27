# Hands O Speak

Hands O Speak is a sign-language recognition demo. The browser opens the
webcam, MediaPipe extracts 21 ordered `(x, y, z)` landmarks, and the Flask API
uses the trained Random Forest to classify the resulting 63 features. The
college-demo interface exposes HELLO, OKAY, PLEASE, EAT, HELP, WATER, GO,
LOVE, UNDERSTAND, YES, SORRY, and THANK YOU. HELLO and OKAY use the existing
validated binary classifier. The remaining supported labels use the existing
22-class model with demo filtering. Other trained classes are withheld.

## Project structure

```text
backend/app.py                     Flask website, health, and prediction API
frontend/                          Website HTML, CSS, and browser camera code
frontend/config.js                 Optional deployed Flask API URL
model/assets/hand_landmarker.task  MediaPipe hand landmark model
model/hello_model.pkl              Existing legacy hello-only model
model/sign_model.joblib            Existing trained model
model/recognition.py               Shared model loading and inference helpers
model/predict.py                   Optional Python/OpenCV webcam demo
model/dataset/raw/<label>/         Collected genuine video clips
model/dataset/processed/           Extracted landmark CSV
model/dataset/collect_data.py      Webcam data collection
model/dataset/extract_landmarks.py MediaPipe landmark extraction
model/dataset/train_model.py       Multiclass model training
model/dataset/run_pipeline.py      One-command extraction and training
backend/requirements.txt           Minimal pinned backend dependencies
render.yaml                        Render API deployment blueprint
```

The extractor reads recordings only from the canonical
`model/dataset/raw/<label>/` folders. It does not use the older
`model/dataset/dataset/raw/` directory.

## Technologies and AI pipeline

- Flask and Flask-CORS serve the site and `/health` and `/predict` endpoints.
- Browser MediaPipe Tasks Vision detects one hand using
  `model/assets/hand_landmarker.task`.
- Each frame is flattened in the order `x0,y0,z0,...,x20,y20,z20` and sent to
  Flask as 63 numeric values.
- The Random Forest returns a class and confidence. The API only accepts the
  12 supported demo commands listed above. HELLO and OKAY use the binary
  classifier; all other labels use the existing 22-class model with filtering.
  The browser requires a stable majority across recent accepted responses
  before displaying a word.
- If no hand is detected, the interface clears the recognized sign and shows
  `No hand detected`.
- The website reports recorded video counts and trained classes. Flask checks
  for a newly trained model on `/health` and `/predict`, so it can start using
  the model after the pipeline saves it without a server restart.

The browser downloads its MediaPipe JavaScript and WebAssembly runtime from
jsDelivr, so an internet connection is required. Locally, serve the site over
Flask at `http://127.0.0.1:5001`; do not open the HTML using `file://`.
GitHub Pages can host only the static frontend, not Flask or model inference.
The page therefore displays a backend configuration error instead of silently
trying to call a nonexistent API. Set `apiBaseUrl` in `frontend/config.js` to a
deployed Flask service URL when one is available.

## Collect sign data

Activate the project environment and create all label folders:

```bash
source .venv/bin/activate
python model/dataset/collect_data.py --prepare
```

Start the collector for one label:

```bash
python model/dataset/collect_data.py
```

Enter one of the listed labels. Press **R** to save a genuine three-second
webcam clip and **Q** to stop. Run the command again for each label. The
supported collection labels are:

`hello`, `yes`, `no`, `thank_you`, `please`, `sorry`, `help`, `stop`, `come`,
`go`, `eat`, `drink`, `water`, `love`, `good`, `bad`, `home`, `school`,
`friend`, `understand`, `okay`, `want`, and `where`.

Record varied, real examples, preferably from multiple recording sessions,
people, and backgrounds. Start with at least 3 distinct clips per sign; more
examples improve reliability.
Training requires at least two distinct clips for every included label.
Empty label folders are only placeholders; no training data is fabricated.

## Process recordings and train with one command

```bash
python model/dataset/run_pipeline.py
```

After collecting clips, this command extracts their landmarks into
`model/dataset/processed/landmarks.csv` and retrains
`model/sign_model.joblib`. It uses real videos in all label folders, including
the existing hello recordings. Empty folders are ignored; no videos, CSV rows,
or model samples are invented.

Training stops with an actionable message if fewer than two labels have
samples, or if any included label has fewer than two distinct recordings.
There is no `other` class, so unfamiliar gestures may be assigned to a trained
sign. Evaluation with only a few recordings per label is preliminary; collect
more varied clips for a more reliable model.

The stages can also be run separately when debugging:

```bash
python model/dataset/extract_landmarks.py --sample-fps 10
python model/dataset/train_model.py
```

Training holds out whole recordings for evaluation to avoid splitting adjacent
frames from one clip between train and test. It saves
`model/sign_model.joblib`. It refuses to train if there are too few recordings
to keep evaluation separate. Labels without recordings are not trained.

## Start the website

```bash
cd /Users/harshini/Documents/HandsOSpeak
source .venv/bin/activate
PORT=5001 python backend/app.py
```

Open `http://127.0.0.1:5001`, allow webcam access, and click **Start Camera**.
Install dependencies into the environment if needed:

```bash
pip install -r model/requirements.txt
```

The optional standalone webcam demo is:

```bash
python model/predict.py
```

## Currently supported signs and limitations

The live demo exposes 12 commands: HELLO, OKAY, PLEASE, EAT, HELP, WATER, GO,
LOVE, UNDERSTAND, YES, SORRY, and THANK YOU. HELLO and OKAY use a recording-
level validated binary classifier. The other commands use the existing 22-
class model with predictions outside the demo allowlist rejected. This is a
small, frame-correlated validation set, not a production accuracy guarantee.
No new or synthetic training data was created.

Unfamiliar signs can still resemble HELLO or OKAY because there is no `other`
class. The classifier uses individual landmark frames, not a full gesture
trajectory. Record focused, varied samples and validate by recording session
before enabling more signs.

## Deployment

The root `index.html` is the GitHub Pages entry point and forwards to
`frontend/index.html`. Pages cannot run the Python API. `render.yaml` provides
a Render web-service configuration for Flask and does not retrain the model during deployment.
It uses the committed `model/dataset/processed/landmarks.csv` and existing
model files. After
the API service is deployed, put its assigned HTTPS URL in
`frontend/config.js` as `apiBaseUrl`. CORS is restricted to this repository's
GitHub Pages origin by the Render blueprint.

The single deployment-specific manual step is to deploy the Flask service from
this repository and set its resulting URL in `frontend/config.js`.
