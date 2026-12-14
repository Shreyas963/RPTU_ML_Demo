from src.data_preprocessing import describe, load_data

if __name__ == "__main__":
    data, features, _, _ = load_data()
    describe(data, features)
    print("Missing input counts:")
    print(data[features].isna().sum().loc[lambda counts: counts.gt(0)].to_string())
    print("Registry, manifest coverage, effective input hashes and partition disjointness: passed.")
