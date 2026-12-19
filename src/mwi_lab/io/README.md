# `io/`: loading data

| File | Contents |
|---|---|
| `loader.py` | `load_dataset(path)` dispatcher: Touchstone `.sNp` (`load_touchstone`), CSV S-parameters with a `CSVColumnMapping`, scientific arrays (`.npz`, `.mat`, `.h5`) through `load_scientific_array`, and antenna coordinates through `load_coordinates`. |
| `multi_s2p.py` | `assemble_multi_s2p(files)` builds one multistatic dataset from many 2-port files. `suggest_pair_from_filename` guesses Tx/Rx from names like `T3_R7.s2p`, and the result is an `MultiS2PAssemblyReport`. |

Exporters live in `export/writers.py`. To add a format, add a `load_xxx(path) -> MWIDataset` here and
register its extension in `load_dataset`.
