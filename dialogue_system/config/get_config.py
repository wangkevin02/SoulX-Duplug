import argparse
import json

from runtime import get_model_path, get_value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("key")
    parser.add_argument("--resolve-path", action="store_true")
    args = parser.parse_args()

    value = get_model_path(args.key) if args.resolve_path else get_value(args.key)
    if isinstance(value, (dict, list)):
        print(json.dumps(value))
        return
    print(value)


if __name__ == "__main__":
    main()
