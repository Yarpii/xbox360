# Security policy

## Reporting a vulnerability

Please do not publish suspected vulnerabilities in a public issue. Contact the
repository owner privately through the security-reporting method listed on the
GitHub repository. Include the affected version, reproduction steps, and likely
impact. If private vulnerability reporting is enabled on GitHub, use the
repository's **Security** tab.

## Data and model safety

- The viewers process camera frames locally. Frames are saved only when an
  export option is supplied and the save command is used.
- Tensor exports and preview images can contain information about people and
  private spaces. Review them before sharing; generated captures are ignored by
  Git.
- TensorFlow Hub and Ultralytics may access the network to download model files.
- PyTorch model files can contain executable serialized data. Load `.pt` files
  only from a source you trust. Downloaded weights are ignored by Git and should
  not be redistributed without checking their source and license.
- Do not run the application or its dependency installation commands as root.
  The hardware setup script requests `sudo` only for system package and device
  configuration steps.

## Supported versions

Security fixes are provided on the latest revision of the default branch. This
project is experimental and does not currently publish versioned security
releases.

