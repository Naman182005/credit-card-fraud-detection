# Verification Record

Build environment: Linux, Python 3.13.18, scikit-learn 1.9.1, pandas 3.0.5, NumPy 2.5.3, 2 CPU cores. Package installation and the Kaggle site were blocked.

## Executed

| Item | Result |
| --- | --- |
| EDA and training on 60,000 synthetic rows (`./train.sh`) | Completed; models and reports saved |
| Rehearsal on 284,807 synthetic rows | Completed in 522 s; output discarded, not shipped |
| Test suite (`./test.sh`) | 61 passed, 8 skipped |
| `./run.sh` | API started; reported that Streamlit is missing |
| `scripts.check_api` against the Starlette fallback server | GET and POST endpoints answered 200 |
| `/feedback` and error cases over HTTP | Covered by tests and manual calls |
| `scripts.init_database` | Database created |
| `scripts.download_data` | Failed to download as expected here and printed manual instructions |
| Notebook code cells | Ran in order as plain Python, not inside Jupyter |

## Written but not executed

| Item | Why | How to verify |
| --- | --- | --- |
| FastAPI app and `/docs` | FastAPI not installed | `test.bat`, then `run.bat` and open `/docs` |
| Streamlit dashboard rendering | Streamlit not installed | `test.bat`, then click through all seven pages |
| SHAP explainer path | shap not installed | Check the method name shown in an explanation |
| XGBoost and LightGBM training | Not installed | Check the training log lists both |
| Windows `.bat` files | No Windows | Run them in order |
| `setup.sh` and `setup.bat` | Installation blocked | Run on a fresh machine |
| Dockerfile and Compose | No Docker daemon | `docker compose up --build` |
| Real dataset | Not reachable | `train.bat --source real` |
| Version ranges in `requirements.txt` for FastAPI and Streamlit | Never resolved | `setup.bat` |

## About the skipped and stand-in tests

The 8 skips are the FastAPI test module (counted once) and 7 Streamlit `AppTest` page tests. Separately, 7 tests run each page's Python code against a stand-in object in place of Streamlit. They catch errors in this project's logic. They do not show that the Streamlit calls are valid or that pages look right.
