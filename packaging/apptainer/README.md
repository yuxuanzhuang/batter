# BATTER Apptainer release (应用容器发布版)

The Linux x86_64 Singularity Image Format (SIF，单文件容器镜像) bundles BATTER, AmberTools, PLUMED, Packmol and the repository's pinned Python forks. A normal BATTER run inside the image reads and writes the same YAML and execution directories as a host run.

```bash
sha256sum -c batter-REVISION-linux-amd64.sif.sha256
apptainer test --cleanenv batter-REVISION-linux-amd64.sif
apptainer run --cleanenv --bind "$PWD:/work" --pwd /work batter-REVISION-linux-amd64.sif run run.yaml
```

Replace `REVISION` with the revision in the delivered filename. For standalone receptor preparation (受体准备), replace `run run.yaml` with `prepare-receptor receptor.pdb --out prepared --config preparation.yaml`. The runtime includes the CPU Amber engine `sander` and the PLUMED kernel (约束势计算库). A site using licensed Amber PMEMD (高性能分子动力学引擎) supplies its compatible executable, libraries and GPU driver through its normal Apptainer bindings and `--nv`. For CPU equilibration tests, set `PMEMD_EXEC`, `PMEMD_CPU_EXEC` and `PMEMD_DPFP_EXEC` to `sander` inside the container. Production free-energy legs (自由能计算分支) require an Amber engine supporting the selected inputs. A submitted scheduler job (调度任务) must execute the generated runner inside the same image, or in the site's equivalent Amber environment.

## Build from source (从源代码构建)

Use a clean Linux x86_64 checkout with the pinned submodules initialized. The build host needs Apptainer, micromamba, Python with PyYAML, and a C/C++ compiler (编译器). Set `CC` and `CXX` when using a conda compiler. Run the script with a new directory outside the checkout. Allow space for the build environment, relocated prefix and compressed image.

```bash
packaging/apptainer/build.sh /scratch/batter-release
```

The build records the source revision, submodule revisions, exact conda package URLs and hashes, and installed Python distributions under `/opt/batter/share/batter-release`. For an existing release, supply its extracted `conda-linux-64.explicit` as the second argument to reuse its exact conda packages. The definition pins the Ubuntu base container by digest. The script runs the image tests and writes the SHA-256 checksum (校验和) beside the SIF.
