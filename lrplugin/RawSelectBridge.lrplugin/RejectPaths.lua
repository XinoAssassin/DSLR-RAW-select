--[[
Turns the server's POSIX target_rel_path into local catalog paths.

RejectPaths.join(root, relPath [, isWindows]) -> full path, or nil for an unusable relPath
RejectPaths.candidates(fullPath) -> paths to try with catalog:findPhotoByPath, in order
]]

local RejectPaths = {}

local find, gsub, lower, upper = string.find, string.gsub, string.lower, string.upper

-- "\" when the root looks like a Windows path (or we run on Windows), else "/".
function RejectPaths.separatorFor(root, isWindows)
	if isWindows or find(root, "\\", 1, true) or find(root, ":", 1, true) then
		return "\\"
	end
	return "/"
end

function RejectPaths.join(root, relPath, isWindows)
	if isWindows == nil then
		isWindows = WIN_ENV and true or false
	end
	if type(root) ~= "string" or root == "" or type(relPath) ~= "string" then
		return nil
	end

	local segments = {}
	for segment in string.gmatch(relPath, "[^/\\]+") do
		if segment == ".." then
			return nil -- never escape the DSLR root
		elseif segment ~= "." then
			segments[#segments + 1] = segment
		end
	end
	if #segments == 0 then
		return nil
	end

	local sep = RejectPaths.separatorFor(root, isWindows)
	local base = gsub(root, "[/\\]+$", "")
	return base .. sep .. table.concat(segments, sep)
end

-- The exact path first, then the same stem with upper/lower-case extensions; a
-- .DNG that is not in the catalog falls back to the .ARW it was converted from.
function RejectPaths.candidates(fullPath)
	local result, seen = {}, {}
	local function add(p)
		if not seen[p] then
			seen[p] = true
			result[#result + 1] = p
		end
	end

	add(fullPath)
	local stem, ext = string.match(fullPath, "^(.*)%.([^%./\\]+)$")
	if stem then
		add(stem .. "." .. upper(ext))
		add(stem .. "." .. lower(ext))
		if upper(ext) == "DNG" then
			add(stem .. ".ARW")
			add(stem .. ".arw")
		end
	end
	return result
end

return RejectPaths
