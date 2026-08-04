# Contributing

Thanks for helping improve Kinect 360 Vision Lab.

## Before submitting a change

1. Keep generated models, captures, caches, and virtual environments out of Git.
2. Preserve CPU operation when adding optional GPU features.
3. Add or update tests for hardware-independent processing logic.
4. Run:

   ```bash
   python -m unittest discover -s tests
   python -m compileall -q *.py
   ```

Hardware-dependent changes should include the Kinect model, Linux distribution,
Python version, and a short description of the manual test performed.

