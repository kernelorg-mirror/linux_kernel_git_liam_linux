/* SPDX-License-Identifier: GPL-2.0 */
#ifndef _LINUX_PROCESSOR_H
#define _LINUX_PROCESSOR_H

#include <linux/compiler.h>

#ifndef cpu_relax
#define cpu_relax()	barrier()
#endif

#endif /* _LINUX_PROCESSOR_H */
