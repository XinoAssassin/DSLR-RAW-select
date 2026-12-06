--[[
Plug-in Manager panel: the two settings SyncRejects needs.
]]

local LrView = import "LrView"

local Prefs = require "Prefs"

local bind = LrView.bind
local share = LrView.share

local function sectionsForTopOfDialog(f, _propertyTable)
	local prefs = Prefs.get()

	return {
		{
			title = "RawSelect 服务器与本机路径",
			bind_to_object = prefs,

			f:row {
				f:static_text {
					title = "服务器地址 (serverUrl)：",
					alignment = "right",
					width = share "rawselect_label_width",
				},
				f:edit_field {
					value = bind "serverUrl",
					width_in_chars = 36,
					immediate = true,
				},
			},
			f:row {
				f:static_text {
					title = "本机 DSLR 根目录 (localDslrRoot)：",
					alignment = "right",
					width = share "rawselect_label_width",
				},
				f:edit_field {
					value = bind "localDslrRoot",
					width_in_chars = 36,
					immediate = true,
				},
			},
			f:row {
				f:static_text {
					title = "localDslrRoot 是本机上 NAS /mnt/data/Pictures/DSLR 的挂载位置，"
						.. "须与 Lightroom 目录里的照片路径前缀一致。\n"
						.. "默认值：Windows " .. "P:\\DSLR" .. "，macOS /Volumes/Pictures/DSLR；"
						.. "服务器默认 " .. Prefs.DEFAULT_SERVER_URL .. "。",
					height_in_lines = 3,
					width_in_chars = 60,
				},
			},
		},
	}
end

return {
	sectionsForTopOfDialog = sectionsForTopOfDialog,
}
