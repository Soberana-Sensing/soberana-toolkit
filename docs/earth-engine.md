# Google Earth Engine products

Products such as Dynamic World are read from Google Earth Engine (GEE) by `soberana_toolkit.gee`.
This needs a Google account with Earth Engine access and a Google Cloud project that is
registered for Earth Engine.

## Credentials

Credentials are never stored in the repository or in a project config file.

1. Install the optional extra: `pip install "soberana-toolkit[gee]"`.
2. Log in once on the machine: `earthengine authenticate`. This writes a token to
   `~/.config/earthengine/` on Linux and macOS, or `%USERPROFILE%\.config\earthengine\` on Windows.
   Keep that folder out of git and out of shared drives.
3. Set the cloud project id in your shell, not in a file:
   `export EE_PROJECT=<your-cloud-project-id>`. Use the project number or id shown in the GEE console.

Configs refer to the id as `${EE_PROJECT}`, which the loader expands from the environment.

## Running

From the project root:

    python -m soberana_toolkit.gee --config config/datasets/dynamic_world.yaml

The example config is `examples/config/datasets/dynamic_world.yaml`. Outputs go to the `output.dir`
in the config, and each one carries the source collection and window in its attributes.

## Sharing

Do not commit `~/.config/earthengine/`, `EE_PROJECT` values in shell history you publish, or screenshots
that show them. If a token leaks, revoke it from your Google account and run `earthengine authenticate`
again.
