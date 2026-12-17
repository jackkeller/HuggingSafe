__version__ = "0.1.0"


def main() -> None:
    import sys

    if "--hardware" in sys.argv[1:]:
        from .hardware import detect

        p = detect()
        print(f"{p.summary()}\nModel memory: ~{p.model_memory_gb:.0f} GB")
        return

    from .app import HuggingSafe

    HuggingSafe().run()
