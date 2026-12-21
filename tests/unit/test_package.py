def test_package_exposes_version():
    import bharat_law
    assert bharat_law.__version__ == "2.0.0.dev0"
