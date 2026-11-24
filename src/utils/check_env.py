"""python -m src.utils.check_env : print library versions and accelerator visibility."""
import importlib
import platform

PKGS = ["numpy", "pandas", "scipy", "sklearn", "torch", "transformers", "sentence_transformers",
        "datasets", "huggingface_hub", "skfuzzy", "fuzzytree", "statsmodels", "mlxtend", "spacy",
        "matplotlib", "yaml", "pyarrow"]


def main():
    print("python", platform.python_version(), platform.platform())
    for p in PKGS:
        try:
            m = importlib.import_module(p)
            print(f"{p:24s} {getattr(m, '__version__', '?')}")
        except Exception as e:  # noqa: BLE001
            print(f"{p:24s} MISSING ({type(e).__name__})")
    try:
        import torch
        print("cuda available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("gpu:", torch.cuda.get_device_name(0))
        print("torch threads:", torch.get_num_threads())
    except Exception:
        pass


if __name__ == "__main__":
    main()
