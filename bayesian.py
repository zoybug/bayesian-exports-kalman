# thin entrypoint — real cli lives in run.py / holdout_eval.py
#   python run.py --mode both --advi-steps 8000
#   python export_data_csv.py   # or: python run.py --export-only

from run import main

if __name__ == "__main__":
    main()
