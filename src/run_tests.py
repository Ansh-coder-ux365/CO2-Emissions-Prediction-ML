
import pytest

if __name__ == "__main__":
    print("Running all project unit tests...\n")

    result = pytest.main(["-v", "tests"])

    if result == 0:
        print("\nALL TESTS PASSED SUCCESSFULLY!")
    else:
        print("\nSOME TESTS FAILED!")

    raise SystemExit(result)
