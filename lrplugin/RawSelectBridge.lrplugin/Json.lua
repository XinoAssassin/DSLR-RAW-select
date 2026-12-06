--[[
Minimal JSON encoder / decoder for Lightroom's Lua 5.1 (which has no JSON library).

Json.decode(text) -> value      null decodes to nil; raises an error on bad input
Json.encode(value) -> string    tables with keys 1..n encode as arrays, else objects
]]

local Json = {}

local byte, char, sub, find, format = string.byte, string.char, string.sub, string.find, string.format
local floor = math.floor

---------------------------------------------------------------------------
-- encode
---------------------------------------------------------------------------

local ESCAPES = { ['"'] = '\\"', ["\\"] = "\\\\", ["\b"] = "\\b", ["\f"] = "\\f",
	["\n"] = "\\n", ["\r"] = "\\r", ["\t"] = "\\t" }

local function encodeString(s)
	return '"' .. string.gsub(s, '[%c"\\]', function(c)
		return ESCAPES[c] or format("\\u%04x", byte(c))
	end) .. '"'
end

local function isArray(t)
	local n = 0
	for k in pairs(t) do
		if type(k) ~= "number" or k < 1 or floor(k) ~= k then
			return false
		end
		if k > n then n = k end
	end
	return n == #t, n
end

local encodeValue

local function encodeTable(t)
	local parts = {}
	local array, n = isArray(t)
	if array then
		for i = 1, n do
			parts[i] = encodeValue(t[i])
		end
		return "[" .. table.concat(parts, ",") .. "]"
	end
	for k, v in pairs(t) do
		parts[#parts + 1] = encodeString(tostring(k)) .. ":" .. encodeValue(v)
	end
	return "{" .. table.concat(parts, ",") .. "}"
end

encodeValue = function(v)
	local tv = type(v)
	if v == nil then
		return "null"
	elseif tv == "boolean" then
		return v and "true" or "false"
	elseif tv == "number" then
		if v ~= v or v == math.huge or v == -math.huge then
			error("Json.encode: cannot encode " .. tostring(v))
		end
		if floor(v) == v and v > -2^53 and v < 2^53 then
			-- not %d: Lua 5.1 casts to a C int, which is 32-bit on Windows
			return format("%.0f", v)
		end
		return format("%.17g", v)
	elseif tv == "string" then
		return encodeString(v)
	elseif tv == "table" then
		return encodeTable(v)
	end
	error("Json.encode: unsupported type " .. tv)
end

function Json.encode(value)
	return encodeValue(value)
end

---------------------------------------------------------------------------
-- decode
---------------------------------------------------------------------------

local function decodeError(text, pos, msg)
	error(format("Json.decode: %s at position %d near '%s'", msg, pos, sub(text, pos, pos + 10)), 0)
end

local function skipWhitespace(text, pos)
	return (find(text, "[^ \t\r\n]", pos)) or (#text + 1)
end

local function utf8Char(code)
	if code < 0x80 then
		return char(code)
	elseif code < 0x800 then
		return char(0xC0 + floor(code / 0x40), 0x80 + code % 0x40)
	elseif code < 0x10000 then
		return char(0xE0 + floor(code / 0x1000), 0x80 + floor(code / 0x40) % 0x40, 0x80 + code % 0x40)
	end
	return char(0xF0 + floor(code / 0x40000), 0x80 + floor(code / 0x1000) % 0x40,
		0x80 + floor(code / 0x40) % 0x40, 0x80 + code % 0x40)
end

local SIMPLE_ESCAPES = { ['"'] = '"', ["\\"] = "\\", ["/"] = "/", b = "\b", f = "\f",
	n = "\n", r = "\r", t = "\t" }

local function decodeString(text, pos)
	-- pos points at the opening quote
	local parts = {}
	local i = pos + 1
	while true do
		local j = find(text, '["\\]', i)
		if not j then decodeError(text, pos, "unterminated string") end
		parts[#parts + 1] = sub(text, i, j - 1)
		if sub(text, j, j) == '"' then
			return table.concat(parts), j + 1
		end
		local e = sub(text, j + 1, j + 1)
		if SIMPLE_ESCAPES[e] then
			parts[#parts + 1] = SIMPLE_ESCAPES[e]
			i = j + 2
		elseif e == "u" then
			local hex = sub(text, j + 2, j + 5)
			if not find(hex, "^%x%x%x%x$") then decodeError(text, j, "bad \\u escape") end
			local code = tonumber(hex, 16)
			i = j + 6
			if code >= 0xD800 and code <= 0xDBFF then
				local low = find(text, "^\\u[dD][c-fC-F]%x%x", i) and tonumber(sub(text, i + 2, i + 5), 16)
				if not low then decodeError(text, j, "unpaired surrogate") end
				code = 0x10000 + (code - 0xD800) * 0x400 + (low - 0xDC00)
				i = i + 6
			end
			parts[#parts + 1] = utf8Char(code)
		else
			decodeError(text, j, "bad escape")
		end
	end
end

local decodeValue

local function decodeArray(text, pos)
	local result, n = {}, 0
	pos = skipWhitespace(text, pos + 1)
	if sub(text, pos, pos) == "]" then return result, pos + 1 end
	while true do
		local v
		v, pos = decodeValue(text, pos)
		n = n + 1
		result[n] = v
		pos = skipWhitespace(text, pos)
		local c = sub(text, pos, pos)
		if c == "]" then return result, pos + 1 end
		if c ~= "," then decodeError(text, pos, "expected ',' or ']'") end
		pos = pos + 1
	end
end

local function decodeObject(text, pos)
	local result = {}
	pos = skipWhitespace(text, pos + 1)
	if sub(text, pos, pos) == "}" then return result, pos + 1 end
	while true do
		pos = skipWhitespace(text, pos)
		if sub(text, pos, pos) ~= '"' then decodeError(text, pos, "expected string key") end
		local key
		key, pos = decodeString(text, pos)
		pos = skipWhitespace(text, pos)
		if sub(text, pos, pos) ~= ":" then decodeError(text, pos, "expected ':'") end
		local v
		v, pos = decodeValue(text, pos + 1)
		result[key] = v
		pos = skipWhitespace(text, pos)
		local c = sub(text, pos, pos)
		if c == "}" then return result, pos + 1 end
		if c ~= "," then decodeError(text, pos, "expected ',' or '}'") end
		pos = pos + 1
	end
end

local LITERALS = { ["true"] = true, ["false"] = false }

decodeValue = function(text, pos)
	pos = skipWhitespace(text, pos)
	local c = sub(text, pos, pos)
	if c == "{" then
		return decodeObject(text, pos)
	elseif c == "[" then
		return decodeArray(text, pos)
	elseif c == '"' then
		return decodeString(text, pos)
	end
	local s, e = find(text, "^-?%d+%.?%d*[eE]?[-+]?%d*", pos)
	if s then
		local n = tonumber(sub(text, s, e))
		if n == nil then decodeError(text, pos, "bad number") end
		return n, e + 1
	end
	for word, value in pairs(LITERALS) do
		if sub(text, pos, pos + #word - 1) == word then
			return value, pos + #word
		end
	end
	if sub(text, pos, pos + 3) == "null" then
		return nil, pos + 4
	end
	decodeError(text, pos, "unexpected character")
end

function Json.decode(text)
	if type(text) ~= "string" then
		error("Json.decode: expected a string, got " .. type(text), 0)
	end
	local value, pos = decodeValue(text, 1)
	pos = skipWhitespace(text, pos)
	if pos <= #text then decodeError(text, pos, "trailing characters") end
	return value
end

return Json
