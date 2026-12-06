--[[
Library > Plug-in Extras > 同步确认废片

1. GET  <serverUrl>/api/v1/lightroom/pending-rejects
   -> [{"id": 1, "photo_id": 42, "target_rel_path": "2025/2025-05-17/_NJS0001.DNG"}, ...]
2. Find each photo in the catalog under localDslrRoot.
3. Flag the matches Rejected (pickStatus = -1) and add them to collection AI_Rejects.
   No XMP is written and develop settings are untouched.
4. POST <serverUrl>/api/v1/lightroom/ack-rejects  {"ids": [...]} for the matched queue rows;
   unmatched rows stay pending on the server.

Files are never deleted here: the user deletes the rejects from Lightroom itself.
]]

local LrApplication = import "LrApplication"
local LrDialogs = import "LrDialogs"
local LrFunctionContext = import "LrFunctionContext"
local LrHttp = import "LrHttp"
local LrProgressScope = import "LrProgressScope"
local LrTasks = import "LrTasks"

local Json = require "Json"
local Prefs = require "Prefs"
local RejectPaths = require "RejectPaths"

local PENDING_PATH = "/api/v1/lightroom/pending-rejects"
local ACK_PATH = "/api/v1/lightroom/ack-rejects"
local COLLECTION_NAME = "AI_Rejects"
local DIALOG_TITLE = "RawSelect 废片同步"
local HTTP_TIMEOUT = 30
local MAX_LISTED_MISSING = 5

local function baseUrl(prefs)
	return (string.gsub(Prefs.trim(prefs.serverUrl), "/+$", ""))
end

-- nil when the response is a 2xx, else a message for the user.
local function httpProblem(url, body, headers)
	if body == nil then
		local err = headers and headers.error
		local reason = err and (err.name or err.errorCode or err.nativeCode) or "未知错误"
		return string.format("无法连接 %s：%s", url, tostring(reason))
	end
	local status = headers and tonumber(headers.status)
	if status and (status < 200 or status >= 300) then
		return string.format("%s 返回 HTTP %s：%s", url, tostring(status), string.sub(body, 1, 200))
	end
	return nil
end

local function fetchPending(base)
	local url = base .. PENDING_PATH
	local body, headers = LrHttp.get(url, nil, HTTP_TIMEOUT)
	local problem = httpProblem(url, body, headers)
	if problem then
		return nil, problem
	end
	local ok, items = pcall(Json.decode, body)
	if not ok or type(items) ~= "table" then
		return nil, string.format("%s 返回的不是 JSON 数组：%s", url, ok and string.sub(body, 1, 200) or items)
	end
	return items
end

local function ackRejects(base, ids)
	local url = base .. ACK_PATH
	local body, headers = LrHttp.post(url, Json.encode({ ids = ids }),
		{ { field = "Content-Type", value = "application/json" } }, "POST", HTTP_TIMEOUT)
	return httpProblem(url, body, headers)
end

local function findPhoto(catalog, root, relPath)
	local fullPath = RejectPaths.join(root, relPath)
	if not fullPath then
		return nil
	end
	for _, candidate in ipairs(RejectPaths.candidates(fullPath)) do
		local photo = catalog:findPhotoByPath(candidate)
		if photo then
			return photo
		end
	end
	return nil
end

local function syncRejects(context)
	LrDialogs.attachErrorDialogToFunctionContext(context)

	local prefs = Prefs.get()
	local base = baseUrl(prefs)
	local root = Prefs.trim(prefs.localDslrRoot)

	local progress = LrProgressScope {
		title = "RawSelect：同步确认废片",
		functionContext = context,
	}
	progress:setCaption("正在拉取待同步队列…")

	local items, problem = fetchPending(base)
	if not items then
		LrDialogs.message(DIALOG_TITLE, problem, "critical")
		return
	end
	if #items == 0 then
		LrDialogs.message(DIALOG_TITLE, "服务器上没有待同步的确认废片。", "info")
		return
	end

	-- 1. look up every queue row in the catalog
	local catalog = LrApplication.activeCatalog()
	local photos, ackIds, missing = {}, {}, {}
	local seenPhoto = {}
	progress:setCaption("正在目录中查找照片…")
	for i, item in ipairs(items) do
		if progress:isCanceled() then
			return
		end
		progress:setPortionComplete(i - 1, #items)

		local valid = type(item) == "table" and item.id ~= nil and type(item.target_rel_path) == "string"
		local relPath = valid and item.target_rel_path or nil
		local photo = valid and findPhoto(catalog, root, relPath) or nil
		if photo then
			ackIds[#ackIds + 1] = item.id
			if not seenPhoto[photo.localIdentifier] then
				seenPhoto[photo.localIdentifier] = true
				photos[#photos + 1] = photo
			end
		else
			missing[#missing + 1] = tostring(relPath)
		end
	end

	-- 2. flag Rejected and collect, in one undoable catalog write
	local flagged = 0
	if #photos > 0 then
		progress:setCaption("正在标记拒绝旗标 X…")
		catalog:withWriteAccessDo("RawSelect 标记废片黑旗", function()
			for _, photo in ipairs(photos) do
				photo:setRawMetadata("pickStatus", -1)
			end
			local collection = catalog:createCollection(COLLECTION_NAME, nil, true)
			collection:addPhotos(photos)
			flagged = #photos
		end, { timeout = 60 })
		if flagged == 0 then
			LrDialogs.message(DIALOG_TITLE, "Lightroom 目录正忙，未能获得写入权限。请稍后重试。", "warning")
			return
		end
	end
	progress:setPortionComplete(1, 1)

	-- 3. tell the server which rows are done
	local ackProblem = nil
	if #ackIds > 0 then
		progress:setCaption("正在回传同步结果…")
		ackProblem = ackRejects(base, ackIds)
	end

	-- 4. summary
	local lines = {
		string.format("已将 %d 张照片标为拒绝旗标 X，并加入收藏夹「%s」。", flagged, COLLECTION_NAME),
	}
	if #missing > 0 then
		lines[#lines + 1] = ""
		lines[#lines + 1] = string.format("%d 条记录在目录中找不到（保留在服务器队列中，请检查本机 DSLR 根目录 %s）：",
			#missing, root)
		for i = 1, math.min(#missing, MAX_LISTED_MISSING) do
			lines[#lines + 1] = "  " .. missing[i]
		end
		if #missing > MAX_LISTED_MISSING then
			lines[#lines + 1] = string.format("  …… 另有 %d 条", #missing - MAX_LISTED_MISSING)
		end
	end
	if ackProblem then
		lines[#lines + 1] = ""
		lines[#lines + 1] = "回传服务器失败（下次同步会重复标记同一批照片，无副作用）：" .. ackProblem
	end
	if flagged > 0 then
		lines[#lines + 1] = ""
		lines[#lines + 1] = string.format("下一步：打开收藏夹「%s」复核，然后按 Ctrl+Backspace（macOS：Cmd+Delete）"
			.. "删除被拒绝的照片并选择「从磁盘删除」。由 Lightroom 自己删除文件，目录里不会留下带「!」的缺失照片。",
			COLLECTION_NAME)
	end

	local style = (#missing > 0 or ackProblem) and "warning" or "info"
	LrDialogs.message(DIALOG_TITLE, table.concat(lines, "\n"), style)
end

LrTasks.startAsyncTask(function()
	LrFunctionContext.callWithContext("RawSelectSyncRejects", syncRejects)
end)
