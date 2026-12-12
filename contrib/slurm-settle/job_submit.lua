-- SPDX-FileCopyrightText: 2026 The YAWN authors
-- SPDX-License-Identifier: GPL-2.0-or-later
--[[
Optional, for slurmctld's job_submit/lua (JobSubmitPlugins=lua; the file goes next to slurm.conf as job_submit.lua):
gives a job, when it is submitted, the SiteFactor the settling role computed at its last run for the job's user and
account (`settle.py run ... --table TABLE`), so that a job submitted between two runs carries the shared model's use at
once instead of from the next run. If you have a job_submit.lua already, add the body of slurm_job_submit to yours. A
job that already has a SiteFactor (set earlier in your script) is left alone.
--]]

local TABLE = "/var/lib/yawn-slurm/site_factor.txt"  -- the settling role's --table, on this host, readable by SlurmUser
local values, read_at, said = {}, -1, nil

local function current()
	local now = os.time()
	if now - read_at >= 10 then  -- read again at most every 10 s
		local t, f, err = {}, io.open(TABLE, "r")
		if f then
			for line in f:lines() do
				local uid, account, value = line:match("^(%d+) (%S+) (%-?%d+)$")
				if uid then t[uid .. " " .. account] = tonumber(value) end
			end
			f:close()
		end
		if (err or nil) ~= said then  -- once per change: without the table no job gets a value
			said = err
			if err then slurm.log_error("job_submit.lua (YAWN): cannot read %s: %s", TABLE, err) end
		end
		values, read_at = t, now
	end
	return values
end

function slurm_job_submit(job_desc, part_list, submit_uid)
	if job_desc.site_factor == slurm.NO_VAL then
		local account = job_desc.account or job_desc.default_account
		local value = account and current()[string.format("%d", job_desc.user_id) .. " " .. account]
		if value and value ~= 0 then
			job_desc.site_factor = value % 4294967296  -- as Slurm stores it: a negative double would not fit everywhere
		end
	end
	return slurm.SUCCESS
end

function slurm_job_modify(job_desc, job_rec, part_list, modify_uid)
	return slurm.SUCCESS
end
