# React + Vite

This template provides a minimal setup to get React working in Vite with HMR and some ESLint rules.

Currently, two official plugins are available:

- [@vitejs/plugin-react](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react) uses [Oxc](https://oxc.rs)
- [@vitejs/plugin-react-swc](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react-swc) uses [SWC](https://swc.rs/)

## React Compiler

The React Compiler is not enabled on this template because of its impact on dev & build performances. To add it, see [this documentation](https://react.dev/learn/react-compiler/installation).

## Expanding the ESLint configuration

If you are developing a production application, we recommend using TypeScript with type-aware lint rules enabled. Check out the [TS template](https://github.com/vitejs/vite/tree/main/packages/create-vite/template-react-ts) for information on how to integrate TypeScript and [`typescript-eslint`](https://typescript-eslint.io) in your project.

---

# Pull Request Resolution Time Prediction

This project guesses how long a GitHub pull request (PR) will take to be merged or closed. It only uses details known when the PR is opened.

## What you get

- Chance that the PR will be merged (from our Project 2 model)
- Chance of each time range for merging
- Chance of each time range for closing without merging

The time ranges are:

- Within 1 day
- 1 to 7 days
- 7 to 30 days
- Not within 30 days

## Folders

- `api/` - the server that the web page talks to
- `data/` - the saved PR data
- `ml/` - the code that prepares data and trains the models
- `models/` - the saved models
- `web/` - the web page

## How to run the backend

Run these in the main project folder (Windows PowerShell):

```
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m api.api
```

The server runs at `http://127.0.0.1:5000`. Keep the terminal open while using it.

- `GET /repos` gives the list of repositories.
- `POST /predict` needs a `title`, `author` and `repo`, and gives back the results.

## How to train the models again (optional)

Run these one at a time:

```
python ml/features.py
python -m ml.train
python -m ml.train_torch
python -m ml.tune
python -m ml.final
```

| File | What it does |
|---|---|
| `features.py` | Cleans the data and prepares it for the models |
| `train.py` | Trains simple models to compare with |
| `train_torch.py` | Trains the neural network (PyTorch) |
| `tune.py` | Tries different settings to find better ones (this is slow) |
| `final.py` | Trains, tests and saves the final model |
| `p2_features.py`, `predict_features.py` | Prepare the inputs for the Project 2 model |

To see the training results:

```
mlflow ui --backend-store-uri sqlite:///models/mlflow.db
```

## Good to know

- The PR history comes from saved data, so newer PRs are not included.
- The results are guesses, not promises.
