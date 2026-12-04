add_rules("mode.release")
add_repositories("my-repo ../ygo-agent/repo")
add_requires("ygopro-core 0.0.3", "pybind11 2.13.*", "fmt 10.2.*", "glog 0.6.0",
             "sqlite3 3.43.0+200", "concurrentqueue 1.0.4", "unordered_dense 4.4.*",
             "sqlitecpp 3.2.1")
target("_ygoreplay")
    add_rules("python.library")
    set_languages("c++17")
    set_targetdir(".")
    add_files("../../scripts/replay/duel.cpp")
    add_includedirs("../ygo-agent/ygoenv")
    add_packages("pybind11", "fmt", "glog", "concurrentqueue", "sqlitecpp", "unordered_dense", "ygopro-core")
