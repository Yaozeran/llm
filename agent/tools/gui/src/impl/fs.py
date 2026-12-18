"""Save a browser page as HTML through the macOS Save As dialog."""

from pathlib import Path
import subprocess
import time


def validate_output(output: Path) -> None:
    if output.suffix.lower() != ".html":
        raise ValueError("Output path must end in .html")
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output already exists: {output}")
    if not output.parent.is_dir():
        raise ValueError(f"Output directory does not exist: {output.parent}")


SAVE_DIALOG_SCRIPT = r"""
on run argv
    set {appName, folderPath, fileName} to argv
    set stage to "finding the Save As dialog"
    set saveDialog to missing value
    try
        with timeout of 8 seconds
            tell application "System Events"
                tell application process appName
                    repeat 40 times
                        if not frontmost then error "The browser lost focus"
                        if exists window 1 then
                            if exists sheet 1 of window 1 then
                                set saveDialog to sheet 1 of window 1
                                exit repeat
                            else if exists attribute "AXDefaultButton" of window 1 then
                                set defaultButton to value of attribute "AXDefaultButton" of window 1
                                if defaultButton is not missing value and name of defaultButton is "Save" then
                                    set saveDialog to window 1
                                    exit repeat
                                end if
                            end if
                        end if
                        delay 0.25
                    end repeat
                    if saveDialog is missing value then error "No Save As sheet or window appeared"

                    set stage to "selecting the HTML format"
                    set htmlFormats to {"Webpage, HTML Only", "HTML Only", "Page Source"}
                    set formatSelected to false
                    -- Fetch the list before indexing it so System Events receives resolved UI elements.
                    set dialogControls to get entire contents of saveDialog
                    repeat with controlIndex from 1 to count of dialogControls
                        set controlItem to item controlIndex of dialogControls
                        if role of controlItem is "AXPopUpButton" then
                            if value of controlItem is in htmlFormats then
                                set formatSelected to true
                                exit repeat
                            end if
                            click controlItem
                            delay 0.2
                            repeat with itemName in htmlFormats
                                if exists menu item (contents of itemName) of menu 1 of controlItem then
                                    click menu item (contents of itemName) of menu 1 of controlItem
                                    set formatSelected to true
                                    exit repeat
                                end if
                            end repeat
                            if formatSelected then exit repeat
                            key code 53
                        end if
                    end repeat
                    if not formatSelected then error "No HTML Only or Page Source option was found"

                    set stage to "finding the filename field"
                    set nameField to missing value
                    set dialogControls to get entire contents of saveDialog
                    repeat with controlIndex from 1 to count of dialogControls
                        set controlItem to item controlIndex of dialogControls
                        if role of controlItem is "AXTextField" then
                            if nameField is missing value then set nameField to controlItem
                            if focused of controlItem then
                                set nameField to controlItem
                                exit repeat
                            end if
                        end if
                    end repeat
                    if nameField is missing value then error "No filename field was found"

                    set stage to "navigating to the output folder"
                    if not frontmost then error "The browser lost focus"
                    keystroke "g" using {command down, shift down}
                    set folderField to missing value
                    repeat 20 times
                        if not frontmost then error "The browser lost focus"
                        set focusedItem to value of attribute "AXFocusedUIElement"
                        if focusedItem is not missing value and focusedItem is not nameField then
                            if role of focusedItem is "AXTextField" or role of focusedItem is "AXComboBox" then
                                set folderField to focusedItem
                                exit repeat
                            end if
                        end if
                        delay 0.2
                    end repeat
                    if folderField is missing value then error "Go to Folder did not expose an input field"
                    keystroke "a" using command down
                    keystroke folderPath
                    delay 0.4
                    key code 36
                    repeat 20 times
                        if not (exists folderField) then exit repeat
                        delay 0.2
                    end repeat
                    if exists folderField then error "Go to Folder did not close"

                    set stage to "confirming the save"
                    if not frontmost then error "The browser lost focus"
                    set value of nameField to fileName
                    set saveButton to missing value
                    if exists attribute "AXDefaultButton" of saveDialog then
                        set saveButton to value of attribute "AXDefaultButton" of saveDialog
                    end if
                    if saveButton is missing value then
                        set dialogControls to get entire contents of saveDialog
                        repeat with controlIndex from 1 to count of dialogControls
                            set controlItem to item controlIndex of dialogControls
                            if role of controlItem is "AXButton" and name of controlItem is "Save" then
                                set saveButton to controlItem
                                exit repeat
                            end if
                        end repeat
                    end if
                    if saveButton is missing value then error "No Save button was found"
                    if not (enabled of saveButton) then error "The Save button is disabled"
                    perform action "AXPress" of saveButton
                end tell
            end tell
        end timeout
    on error errorMessage number errorNumber
        error stage & ": " & errorMessage number errorNumber
    end try
end run
"""


def confirm_html_save(app: str, output: Path) -> None:
    validate_output(output)
    try:
        process = subprocess.run(
            ["/usr/bin/osascript", "-", app, str(output.parent), output.name],
            input=SAVE_DIALOG_SCRIPT,
            capture_output=True,
            text=True,
            timeout=45,
        )
    except subprocess.TimeoutExpired as error:
        raise ValueError("Timed out operating the Save As dialog") from error
    if process.returncode:
        raise ValueError(f"Could not save HTML in {app}: {process.stderr.strip()}")


def wait_for_file(output: Path) -> Path:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if output.is_file() and output.stat().st_size:
            return output
        time.sleep(0.25)
    raise ValueError(f"No HTML file was saved at {output}")
