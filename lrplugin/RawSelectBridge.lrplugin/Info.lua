--[[
RawSelectBridge.lrplugin — Lightroom Classic manifest.

Pulls the confirmed-reject queue from rawselect-server, flags those photos as
Rejected (pickStatus = -1) and gathers them in the "AI_Rejects" collection.
The plugin never deletes files: the user does that from Lightroom itself.
]]

return {
	LrSdkVersion = 11.0,
	LrSdkMinimumVersion = 10.0,

	LrToolkitIdentifier = "local.rawselect.bridge",
	LrPluginName = "RawSelect 废片同步桥接",

	LrPluginInfoProvider = "PluginInfoProvider.lua",

	LrLibraryMenuItems = {
		{
			title = "同步确认废片（标黑旗 X 并归入 AI_Rejects）",
			file = "SyncRejects.lua",
		},
	},

	VERSION = { major = 13, minor = 0, revision = 0 },
}
