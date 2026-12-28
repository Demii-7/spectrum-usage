# Data

The measurements and model weights are hosted separately (see the link in the main README). Unpack the measurements from the top folder of this repository, then link them to the names that the code reads:

```bash
tar xzf data.tar.gz
tar xzf other-data.tar.gz   # only for some of the transfer experiments
python data/link_files.py
```
