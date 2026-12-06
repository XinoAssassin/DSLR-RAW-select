--[[
Plugin preferences shared by the Plug-in Manager panel and SyncRejects.

serverUrl      base URL of rawselect-server (no trailing slash needed)
localDslrRoot  this machine's mount of /mnt/data/Pictures/DSLR; the server's
               POSIX target_rel_path is joined onto it
]]

local LrPrefs = import "LrPrefs"

local Prefs = {}

Prefs.DEFAULT_SERVER_URL = "http://192.168.2.33:8780"

if WIN_ENV then
	Prefs.DEFAULT_LOCAL_ROOT = "P:\\DSLR"
else
	Prefs.DEFAULT_LOCAL_ROOT = "/Volumes/Pictures/DSLR"
end

local function trim(s)
	return (string.gsub(s or "", "^%s*(.-)%s*$", "%1"))
end

-- Returns the plugin prefs object with empty / missing values reset to defaults.
function Prefs.get()
	local prefs = LrPrefs.prefsForPlugin()
	if trim(prefs.serverUrl) == "" then
		prefs.serverUrl = Prefs.DEFAULT_SERVER_URL
	end
	if trim(prefs.localDslrRoot) == "" then
		prefs.localDslrRoot = Prefs.DEFAULT_LOCAL_ROOT
	end
	return prefs
end

Prefs.trim = trim

return Prefs
